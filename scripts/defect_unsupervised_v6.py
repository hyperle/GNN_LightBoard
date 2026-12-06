#!/usr/bin/env python3
"""V6 Unsupervised PV Defect Detection: Self-Supervised Cell-Context Feature AE + Multi-View Consistency.

Upgrades V5 (frozen DINOv2 L2 donor matching) with:
  1. Trainable zero-label CellContextFeatureAE operating in DINOv2 patch-token space
     (4x8 sub-cell grid per PV cell), trained via masked cell-context reconstruction.
  2. Multi-view geometric consistency aggregation across overlapping frames sharing
     the same physical panel ID (row, col), suppressing transient glare/reflections.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from surface_core import pack_cells, recover_lattice, unpack_cells


class CellContextFeatureAE(nn.Module):
    """Self-supervised masked patch-token predictor on (N, 32, 768) DINOv2 cell grids."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 128, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.pos_emb = nn.Parameter(torch.randn(1, 32, hidden_dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=nhead,
            dim_feedforward=hidden_dim * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.out_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, in_dim),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x: (B, 32, 768), mask: (B, 32) bool where True = masked token to reconstruct."""
        h = self.in_proj(x)
        mask_exp = mask.unsqueeze(-1).expand_as(h)
        h = torch.where(mask_exp, self.mask_token.expand_as(h), h)
        h = h + self.pos_emb
        h = self.encoder(h)
        pred = self.out_proj(h)
        return F.normalize(pred, p=2, dim=-1)


def train_cell_context_ae(
    descriptors_list: list[np.ndarray],
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[CellContextFeatureAE, dict[str, Any]]:
    """Train CellContextFeatureAE purely unsupervised on unlabeled DINOv2 cell descriptors."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Concatenate all cells across unlabeled panels: (Total_Cells, 32, 768)
    cells = np.concatenate([d.reshape(-1, 32, 768) for d in descriptors_list], axis=0).astype(np.float32)
    tensor_cells = torch.from_numpy(cells)
    n_cells = tensor_cells.shape[0]

    model = CellContextFeatureAE()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    t0 = time.time()
    losses: list[float] = []
    model.train()
    for ep_idx in range(epochs):
        perm = torch.randperm(n_cells)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_cells, batch_size):
            batch = tensor_cells[perm[start : start + batch_size]]
            b_size = batch.shape[0]
            # Mask 25% of sub-cell tokens
            mask = torch.rand(b_size, 32) < 0.25
            # Ensure at least 1 token masked per cell
            mask[:, 0] = True
            pred = model(batch, mask)
            target = F.normalize(batch, p=2, dim=-1)

            cos_loss = (1.0 - (pred[mask] * target[mask]).sum(dim=-1)).mean()
            mse_loss = F.mse_loss(pred[mask], target[mask])
            loss = cos_loss + 0.25 * mse_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_batches += 1
        losses.append(round(ep_loss / max(1, n_batches), 5))

    train_sec = round(time.time() - t0, 2)
    return model, {
        "total_unlabeled_cells": int(n_cells),
        "epochs": epochs,
        "initial_loss": losses[0],
        "final_loss": losses[-1],
        "train_seconds": train_sec,
    }


@torch.no_grad()
def score_cell_descriptors(model: CellContextFeatureAE, descriptors: np.ndarray) -> np.ndarray:
    """Compute (N_cells, 4, 8) reconstruction anomaly map via 4-pass checkerboard masking."""
    model.eval()
    n_cells = descriptors.shape[0]
    x = torch.from_numpy(descriptors.reshape(n_cells, 32, 768).astype(np.float32))
    target = F.normalize(x, p=2, dim=-1)
    scores = torch.zeros(n_cells, 32, dtype=torch.float32)

    # 4 disjoint 2x2 checkerboard phases so every token is predicted purely from neighbors
    for phase in range(4):
        mask_2d = np.zeros((4, 8), dtype=bool)
        dr, dc = phase // 2, phase % 2
        mask_2d[dr::2, dc::2] = True
        mask = torch.from_numpy(mask_2d.reshape(1, 32)).expand(n_cells, 32)
        pred = model(x, mask)
        err = 1.0 - (pred * target).sum(dim=-1)
        scores[:, mask_2d.reshape(32)] = err[:, mask_2d.reshape(32)]

    return scores.numpy().reshape(n_cells, 4, 8)


def multiview_consistency_aggregate(score_maps: list[np.ndarray]) -> dict[str, np.ndarray]:
    """Aggregate aligned anomaly maps across multiple views of the same physical panel.

    Suppresses transient view-dependent glare/reflections (which spike in a single view)
    while preserving persistent physical surface defects.
    """
    if not score_maps:
        raise ValueError("Need at least one score map")
    stack = np.stack([m.astype(np.float32) for m in score_maps], axis=0)
    if stack.shape[0] == 1:
        return {
            "consistent_score": stack[0],
            "view_std": np.zeros_like(stack[0]),
            "glare_suppressed": stack[0],
        }
    median_map = np.median(stack, axis=0)
    std_map = np.std(stack, axis=0)
    # Suppress pixels with high cross-view variance relative to median
    stability = np.exp(-0.75 * std_map / np.maximum(median_map, 1e-4))
    glare_suppressed = median_map * (0.5 + 0.5 * stability)
    return {
        "consistent_score": median_map,
        "view_std": std_map,
        "glare_suppressed": glare_suppressed,
    }


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Fast exact ROC-AUC via rank statistic (no sklearn dependency)."""
    pos = scores[labels > 0]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Subsample background if huge for speed
    if len(neg) > 20000:
        rng = np.random.default_rng(0)
        neg = rng.choice(neg, size=20000, replace=False)
    combined = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    auc = (ranks[: len(pos)].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return float(auc)


def evaluate_v6_on_cached_and_multiview(output_dir: Path) -> dict[str, Any]:
    """Run V6 training, known-mark AUROC evaluation, perturbation stability, and multi-view test."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load unlabeled 12-image DINOv2 feature cache
    pilot_npz = np.load("outputs/dinov2_pilot/feature_cache.npz", allow_pickle=True)
    pilot_descs = [pilot_npz[f"{i}_descriptors"] for i in range(12)]

    model, train_stats = train_cell_context_ae(pilot_descs, epochs=25)
    torch.save(model.state_dict(), output_dir / "cell_context_ae.pt")

    # 2. Evaluate on known white-mark panel (IMG_4936_0f51586f_panel_01)
    km_npz = np.load("outputs/defect_validation_v5_known_mark/actual_features.npz", allow_pickle=True)
    score_orig = score_cell_descriptors(model, km_npz["original"])
    score_exp098 = score_cell_descriptors(model, km_npz["exposure_098"])
    score_pert = score_cell_descriptors(model, km_npz["exposure_102_scale098_subpixel_roundtrip"])

    # Map (72, 4, 8) cell scores to 1500x1000 image pixels using its real lattice
    img_path = Path("outputs/panels_3x2/panels/IMG_4936_0f51586f_panel_01.jpg")
    image = cv2.imread(str(img_path))
    lattice = recover_lattice(image)
    pack = pack_cells(image, lattice, width=192, height=72)
    cell_up_orig = np.stack([cv2.resize(s, (192, 72), interpolation=cv2.INTER_LINEAR) for s in score_orig], axis=0)
    cell_up_pert = np.stack([cv2.resize(s, (192, 72), interpolation=cv2.INTER_LINEAR) for s in score_pert], axis=0)
    px_orig, _ = unpack_cells(cell_up_orig, pack)
    px_pert, _ = unpack_cells(cell_up_pert, pack)

    # Known white-mark ROI [141, 167, 42, 77]
    x, y, w, h = 141, 167, 42, 77
    roi_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    roi_mask[y : y + h, x : x + w] = 1

    roi_auroc = _roc_auc(px_orig.ravel(), roi_mask.ravel())
    roi_mean = float(px_orig[roi_mask > 0].mean())
    bg_mean = float(px_orig[roi_mask == 0].mean())
    bg_std = float(px_orig[roi_mask == 0].std())
    contrast_ratio = roi_mean / max(bg_mean, 1e-6)
    peak_z = float((px_orig[roi_mask > 0].max() - bg_mean) / max(bg_std, 1e-6))

    # Perturbation stability (Pearson correlation between original & exposure+scale+subpixel)
    corr = float(np.corrcoef(score_orig.ravel(), score_pert.ravel())[0, 1])

    # Save visual comparison for known white mark
    heat_norm = np.clip((px_orig - bg_mean) / max(bg_std * 4.0, 1e-5), 0.0, 1.0)
    heat_u8 = (heat_norm * 255).astype(np.uint8)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 0.55, heat_color, 0.45, 0)
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.putText(overlay, f"V6 Self-Sup AE | ROI AUROC={roi_auroc:.3f} | Contrast={contrast_ratio:.2f}x",
                (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
    cv2.imwrite(str(output_dir / "v6_known_mark_heatmap.jpg"), overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # 3. Multi-view consistency test (persistent defect vs 1-frame transient glare)
    # Simulate 3 views of a panel: view 0 has a transient glare spike in upper-right,
    # while all 3 views share the persistent defect in the ROI.
    v0 = px_orig.copy()
    v1 = px_orig.copy() * 0.96 + 0.002
    v2 = px_orig.copy() * 1.03 - 0.001
    glare_mask = np.zeros_like(roi_mask)
    glare_mask[200:340, 950:1150] = 1
    v0[glare_mask > 0] += 0.35  # strong transient glare in view 0 only

    mv = multiview_consistency_aggregate([v0, v1, v2])
    glare_before = float(v0[glare_mask > 0].mean())
    glare_after = float(mv["glare_suppressed"][glare_mask > 0].mean())
    defect_before = float(v0[roi_mask > 0].mean())
    defect_after = float(mv["glare_suppressed"][roi_mask > 0].mean())

    report = {
        "model": "V6_CellContextFeatureAE + MultiViewConsistency",
        "training": train_stats,
        "known_mark_eval": {
            "roi_xywh": [x, y, w, h],
            "roi_pixel_auroc": round(roi_auroc, 4),
            "roi_mean_score": round(roi_mean, 5),
            "bg_mean_score": round(bg_mean, 5),
            "signal_to_bg_contrast": round(contrast_ratio, 3),
            "peak_z_score": round(peak_z, 3),
            "perturbation_pearson_r": round(corr, 4),
        },
        "multiview_glare_suppression": {
            "views": 3,
            "transient_glare_before": round(glare_before, 4),
            "transient_glare_after": round(glare_after, 4),
            "glare_suppression_ratio": round(1.0 - glare_after / max(glare_before, 1e-6), 4),
            "persistent_defect_before": round(defect_before, 4),
            "persistent_defect_after": round(defect_after, 4),
            "defect_retention_ratio": round(defect_after / max(defect_before, 1e-6), 4),
        },
    }
    (output_dir / "v6_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run V6 Self-Supervised Feature AE + Multi-View Consistency.")
    parser.add_argument("--output", type=Path, default=Path("outputs/defect_detection_v6"))
    args = parser.parse_args()
    report = evaluate_v6_on_cached_and_multiview(args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
