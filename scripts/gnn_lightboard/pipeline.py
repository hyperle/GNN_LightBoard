#!/usr/bin/env python3
"""Unified GNN_LightBoard V8 Pipeline:
  1. Batched offline DINOv2 ViT-S/14 extraction across all 204 real panels.
  2. Unsupervised training & scoring of Two-Level HierarchicalLatticeGNN.
  3. Closed-loop Multi-View Intrinsic Albedo -> DINOv2 -> GNN glare verification.
  4. Level-1 vs Level-2 ablation (local mark + whole-cell darkening).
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
from scipy import ndimage

from cross_image_features import FrozenDino, area_pool_features
from prepare_dinov2_assets import WEIGHTS_NAME
from surface_core import pack_cells, recover_lattice, unpack_cells

from gnn_lightboard.hierarchical_gnn import (
    HierarchicalLatticeGNN,
    score_hierarchical_gnn,
    train_hierarchical_gnn,
)
from gnn_lightboard.intrinsic_albedo import decompose_intrinsic_albedo, warp_panel_view


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def describe_cells_batched(extractor: FrozenDino, cells: np.ndarray, batch_size: int = 48) -> np.ndarray:
    """Mathematically equivalent batched version of FrozenDino.describe()."""
    n_cells = len(cells)
    if n_cells == 0:
        return np.zeros((0, 4, 8, 768), dtype=np.float32)

    crops = []
    meta = []
    for ci, cell in enumerate(cells):
        for start in (0, 40, 80):
            end = min(start + 112, cell.shape[1])
            crop = cell[:, start:end]
            rgb = cv2.cvtColor(cv2.resize(crop, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            norm = (rgb - MEAN) / STD
            crops.append(np.transpose(norm, (2, 0, 1)))
            meta.append((ci, start))

    tensor_all = torch.from_numpy(np.stack(crops, axis=0))
    tokens_list = []
    with torch.no_grad():
        for s in range(0, len(tensor_all), batch_size):
            batch = tensor_all[s : s + batch_size]
            out = extractor.model.forward_features(batch)["x_norm_patchtokens"].cpu().numpy()
            tokens_list.append(out)
    all_tokens = np.concatenate(tokens_list, axis=0)  # (3*N, 256, 384)

    features = np.zeros((n_cells, 4, 8, 768), dtype=np.float32)
    mass = np.zeros((n_cells, 4, 8, 1), dtype=np.float32)
    cell_w = cells.shape[2]
    for idx, (ci, start) in enumerate(meta):
        crop_w = min(start + 112, cell_w) - start
        tokens = all_tokens[idx].reshape(16, 16, 384)
        contextual = ndimage.uniform_filter(tokens, size=(3, 3, 1), mode="reflect")
        dense = np.concatenate([tokens, contextual], axis=-1)
        pooled = area_pool_features(dense, 5, 4)
        for col in range(8):
            px = (col + 0.5) * cell_w / 8.0
            if start <= px < start + crop_w:
                k = min(4, int((px - start) / crop_w * 5))
                features[ci, :, col] += pooled[:, k]
                mass[ci, :, col] += 1.0

    features = features / np.maximum(mass, 1.0)
    norms = np.linalg.norm(features, axis=-1, keepdims=True)
    return features / np.maximum(norms, 1e-8)


def extract_or_load_panel_features(
    panels_dir: Path,
    cache_dir: Path,
    extractor: FrozenDino,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Extract batched DINOv2 features for all panels with disk caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    jpgs = sorted(panels_dir.glob("*.jpg"))
    if limit is not None:
        jpgs = jpgs[:limit]

    entries: list[dict[str, Any]] = []
    t0 = time.time()
    extracted_new = 0
    for idx, p in enumerate(jpgs):
        npz_path = cache_dir / f"{p.stem}.npz"
        if npz_path.exists():
            d = np.load(npz_path, allow_pickle=False)
            entries.append({"stem": p.stem, "path": p, "descriptors": d["descriptors"]})
            continue
        image = cv2.imread(str(p))
        if image is None:
            continue
        lattice = recover_lattice(image)
        if not lattice.get("reliable", False):
            continue
        pack = pack_cells(image, lattice, width=192, height=72)
        if len(pack["cells"]) < 4:
            continue
        desc = describe_cells_batched(extractor, pack["cells"])
        np.savez_compressed(npz_path, descriptors=desc.astype(np.float16))
        entries.append({"stem": p.stem, "path": p, "descriptors": desc})
        extracted_new += 1
        if extracted_new % 25 == 0:
            print(f"  Extracted DINOv2 for {extracted_new} new panels ({idx + 1}/{len(jpgs)}) in {time.time() - t0:.1f}s")

    return entries


def _map_to_pixels(cell_scores: np.ndarray, image: np.ndarray) -> np.ndarray:
    lattice = recover_lattice(image)
    pack = pack_cells(image, lattice, width=192, height=72)
    up = np.stack([cv2.resize(s, (192, 72), interpolation=cv2.INTER_LINEAR) for s in cell_scores], axis=0)
    px, _ = unpack_cells(up, pack)
    return px


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    if len(neg) > 20000:
        rng = np.random.default_rng(0)
        neg = rng.choice(neg, size=20000, replace=False)
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(combined) + 1)
    n_pos, n_neg = float(len(pos)), float(len(neg))
    return float((ranks[: len(pos)].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def run_full_pipeline(
    panels_dir: Path,
    cache_dir: Path,
    output_dir: Path,
    benchmark_dir: Path,
    limit: int | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = Path("dinov2_assets")
    extractor = FrozenDino(assets_dir / "dinov2", assets_dir / WEIGHTS_NAME, threads=4)

    # 1. Extract/load all 204 panels
    entries = extract_or_load_panel_features(panels_dir, cache_dir, extractor, limit=limit)
    descs_list = [e["descriptors"].astype(np.float32) for e in entries]

    # 2. Train HierarchicalLatticeGNN purely unsupervised across all panels
    model, train_stats = train_hierarchical_gnn(descs_list, epochs_lvl1=25, epochs_lvl2=30)
    torch.save(model.state_dict(), output_dir / "hierarchical_gnn_204.pt")

    # 3. Score all 204 panels
    panel_rankings = []
    for e in entries:
        sc = score_hierarchical_gnn(model, e["descriptors"].astype(np.float32))
        fused = sc["fused_score"]
        panel_rankings.append({
            "stem": e["stem"],
            "mean_score": round(float(fused.mean()), 5),
            "p99_score": round(float(np.percentile(fused, 99)), 5),
            "max_score": round(float(fused.max()), 5),
            "cell_string_max": round(float(sc["cell_string_score"].max()), 5),
        })
    panel_rankings.sort(key=lambda r: -r["p99_score"])

    # 4. Known white-mark evaluation (Level-1 vs Level-1+2)
    km_entry = next((e for e in entries if e["stem"] == "IMG_4936_0f51586f_panel_01"), None)
    km_eval = {}
    if km_entry is not None:
        km_img = cv2.imread(str(km_entry["path"]))
        km_sc = score_hierarchical_gnn(model, km_entry["descriptors"].astype(np.float32))
        px_l1 = _map_to_pixels(km_sc["subcell_score"], km_img)
        px_fused = _map_to_pixels(km_sc["fused_score"], km_img)
        x, y, w, h = 141, 167, 42, 77
        roi_mask = np.zeros(km_img.shape[:2], dtype=np.uint8)
        roi_mask[y : y + h, x : x + w] = 1
        km_eval = {
            "lvl1_roi_auroc": round(_roc_auc(px_l1.ravel(), roi_mask.ravel()), 4),
            "fused_roi_auroc": round(_roc_auc(px_fused.ravel(), roi_mask.ravel()), 4),
            "fused_contrast": round(float(px_fused[roi_mask > 0].mean() / max(px_fused[roi_mask == 0].mean(), 1e-6)), 3),
        }

        # Whole-cell anomaly test: replace 2 cells in a clean panel with darkened/corrupted descriptors
        # to verify Level-2 inter-cell string GAT catches whole-cell faults
        clean_desc = entries[0]["descriptors"].astype(np.float32).copy()
        sc_clean = score_hierarchical_gnn(model, clean_desc)
        corrupt_desc = clean_desc.copy()
        # Perturb entire cell #10 uniformly (simulating whole-cell PID/darkening)
        rng = np.random.default_rng(99)
        noise_vec = rng.normal(size=(1, 1, 768)).astype(np.float32) * 0.45
        corrupt_desc[10] = corrupt_desc[10] + noise_vec
        corrupt_desc[10] /= np.maximum(np.linalg.norm(corrupt_desc[10], axis=-1, keepdims=True), 1e-8)
        sc_corrupt = score_hierarchical_gnn(model, corrupt_desc)
        km_eval["whole_cell_lvl2_response_clean"] = round(float(sc_clean["cell_string_score"][10]), 5)
        km_eval["whole_cell_lvl2_response_fault"] = round(float(sc_corrupt["cell_string_score"][10]), 5)
        km_eval["whole_cell_lvl2_gain"] = round(
            float(sc_corrupt["cell_string_score"][10] / max(sc_clean["cell_string_score"][10], 1e-6)), 2
        )

    # 5. Closed-Loop Intrinsic Albedo -> Real DINOv2 + HierarchicalGNN verification
    closed_loop_albedo = {"status": "skipped"}
    clean_ref_entry = next((e for e in entries if e["stem"] != "IMG_4936_0f51586f_panel_01"), entries[0])
    ref_img = cv2.imread(str(clean_ref_entry["path"]))
    if ref_img is not None:
        h_r, w_r = ref_img.shape[:2]
        yy, xx = np.mgrid[0:h_r, 0:w_r]
        blob = np.exp(-(((xx - w_r * 0.55) / (w_r * 0.14)) ** 2 + ((yy - h_r * 0.45) / (h_r * 0.14)) ** 2))
        glare_view = np.clip(ref_img.astype(np.float32) + blob[..., None] * 155.0, 0, 255).astype(np.uint8)
        view_b = np.clip(ref_img.astype(np.float32) * 0.96, 0, 255).astype(np.uint8)
        view_c = np.clip(ref_img.astype(np.float32) * 1.03, 0, 255).astype(np.uint8)
        decomp = decompose_intrinsic_albedo([glare_view, view_b, view_c])
        albedo_img = decomp["albedo"]

        lat_alb = recover_lattice(albedo_img)
        if lat_alb.get("reliable"):
            pack_raw = pack_cells(glare_view, lat_alb, 192, 72)
            pack_alb = pack_cells(albedo_img, lat_alb, 192, 72)
            d_raw = describe_cells_batched(extractor, pack_raw["cells"])
            d_alb = describe_cells_batched(extractor, pack_alb["cells"])
            sc_raw = score_hierarchical_gnn(model, d_raw)["fused_score"]
            sc_alb = score_hierarchical_gnn(model, d_alb)["fused_score"]
            raw_p99 = float(np.percentile(sc_raw, 99))
            alb_p99 = float(np.percentile(sc_alb, 99))
            closed_loop_albedo = {
                "status": "ok",
                "panel_stem": clean_ref_entry["stem"],
                "raw_glare_p99_anomaly": round(raw_p99, 5),
                "albedo_p99_anomaly": round(alb_p99, 5),
                "false_alarm_p99_reduction": round(1.0 - alb_p99 / max(raw_p99, 1e-6), 4),
                "raw_glare_max_anomaly": round(float(sc_raw.max()), 5),
                "albedo_max_anomaly": round(float(sc_alb.max()), 5),
            }

    report = {
        "pipeline": "GNN_LightBoard Unified Full-Dataset Run",
        "panels_processed": len(entries),
        "training": train_stats,
        "known_mark_and_whole_cell_eval": km_eval,
        "closed_loop_albedo_to_gnn": closed_loop_albedo,
        "top_10_anomalous_panels": panel_rankings[:10],
        "score_summary_across_all_panels": {
            "median_p99": round(float(np.median([r["p99_score"] for r in panel_rankings])), 5),
            "max_p99": round(float(np.max([r["p99_score"] for r in panel_rankings])), 5),
        },
    }
    (output_dir / "full_pipeline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Run full GNN_LightBoard pipeline across all 204 panels.")
    parser.add_argument("--panels", type=Path, default=Path("outputs/panels_3x2/panels"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/dinov2_all_204"))
    parser.add_argument("--output", type=Path, default=Path("outputs/gnn_lightboard_full"))
    parser.add_argument("--benchmark", type=Path, default=Path("outputs/real_seq_benchmark"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    report = run_full_pipeline(args.panels, args.cache, args.output, args.benchmark, limit=args.limit)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
