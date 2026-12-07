#!/usr/bin/env python3
"""5-Dimension Environmental Perturbation Benchmark & Low-FPR / Rank Metrics.

Covers the 5 core outdoor UAV RGB failure modes:
  1. low_light   : Low illumination + sensor read/shot noise
  2. glare       : Specular reflection + overexposure saturation
  3. shadow_soft : Smooth low-frequency illumination envelope drop
  4. shadow_hard : Sharp-edged cast shadow (occlusion boundary)
  5. motion_blur : Directional UAV motion blur + mild scale drift

Metrics:
  - AUROC        : Global ROC-AUC
  - pAUROC@0.05  : Normalized partial AUROC for FPR in [0, 0.05]
  - FPR@95TPR    : False Positive Rate at 95% True Positive Rate
  - PRO          : Per-Region Overlap AUC (for FPR <= 0.30)
  - Kendall-tau  : Rank consistency across compute budgets
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy import ndimage, stats


ENV_MODES = ("clean", "low_light", "glare", "shadow_soft", "shadow_hard", "motion_blur")


def apply_environmental_perturbation(
    image: np.ndarray,
    mode: str,
    severity: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Apply a physically-motivated environmental perturbation to a BGR uint8 panel."""
    if mode == "clean":
        return image.copy()

    rng = np.random.default_rng(seed)
    img = image.astype(np.float32)
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if mode == "low_light":
        gain = max(0.18, 0.35 - 0.12 * (severity - 1.0))
        dark = img * gain
        noise_std = 6.0 + 4.0 * severity
        noise = rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
        return np.clip(dark + noise, 0, 255).astype(np.uint8)

    if mode == "glare":
        cx = rng.uniform(0.25, 0.75) * w
        cy = rng.uniform(0.25, 0.75) * h
        sx = rng.uniform(0.08, 0.16) * w
        sy = rng.uniform(0.08, 0.16) * h
        blob = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        glare = blob[..., None] * (150.0 * severity)
        return np.clip(img + glare, 0, 255).astype(np.uint8)

    if mode == "shadow_soft":
        angle = rng.uniform(0, np.pi)
        proj = (xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)
        offset = rng.uniform(-0.15, 0.15)
        slope = 6.0 / max(severity, 0.5)
        env = 1.0 - (0.55 * min(severity, 1.3)) / (1.0 + np.exp(-slope * (proj - offset)))
        return np.clip(img * env[..., None], 0, 255).astype(np.uint8)

    if mode == "shadow_hard":
        angle = rng.uniform(0, np.pi)
        proj = (xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)
        offset = rng.uniform(-0.18, 0.18)
        # Sharp 2-3px penumbra edge simulating adjacent rack/pole shadow
        env = np.where(proj > offset, 0.32 / max(severity * 0.85, 0.6), 1.0).astype(np.float32)
        env = cv2.GaussianBlur(env, (5, 5), 1.0)
        return np.clip(img * env[..., None], 0, 255).astype(np.uint8)

    if mode == "motion_blur":
        ksize = int(max(5, round(7 + 4 * severity)) // 2 * 2 + 1)
        angle_deg = float(rng.uniform(0, 180))
        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        M = cv2.getRotationMatrix2D((ksize / 2.0, ksize / 2.0), angle_deg, 1.0)
        kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
        kernel /= max(kernel.sum(), 1e-6)
        blurred = cv2.filter2D(img, -1, kernel)
        # Mild scale/perspective drift (downscale & upsample)
        scale = max(0.65, 0.85 - 0.1 * (severity - 1.0))
        small = cv2.resize(blurred, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        restored = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(restored, 0, 255).astype(np.uint8)

    raise ValueError(f"Unknown environmental mode: {mode}")


def inject_structural_defect(
    image: np.ndarray,
    defect_type: str = "crack",
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Inject a localized physical defect (crack or hotspot_burn) and return (img, binary_mask)."""
    rng = np.random.default_rng(seed)
    out = image.copy()
    h, w = out.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    if defect_type == "crack":
        x0 = int(rng.uniform(0.2, 0.7) * w)
        y0 = int(rng.uniform(0.2, 0.7) * h)
        pts = [(x0, y0)]
        angle = rng.uniform(-0.8, 0.8)
        for _ in range(10):
            step = rng.uniform(12, 24)
            angle += rng.uniform(-0.45, 0.45)
            nx = int(np.clip(pts[-1][0] + step * np.cos(angle), 10, w - 10))
            ny = int(np.clip(pts[-1][1] + step * np.sin(angle), 10, h - 10))
            pts.append((nx, ny))
        for i in range(len(pts) - 1):
            cv2.line(out, pts[i], pts[i + 1], (225, 232, 240), thickness=3, lineType=cv2.LINE_AA)
            cv2.line(mask, pts[i], pts[i + 1], 1, thickness=7)
        return out, mask

    if defect_type == "burn_spot":
        cx = int(rng.uniform(0.22, 0.78) * w)
        cy = int(rng.uniform(0.22, 0.78) * h)
        rx = int(rng.uniform(14, 26))
        ry = int(rng.uniform(12, 22))
        cv2.ellipse(out, (cx, cy), (rx, ry), float(rng.uniform(0, 180)), 0, 360, (28, 32, 42), -1)
        cv2.ellipse(out, (cx, cy), (max(4, rx // 2), max(4, ry // 2)), 0, 0, 360, (190, 175, 165), -1)
        cv2.ellipse(mask, (cx, cy), (rx + 2, ry + 2), 0, 0, 360, 1, -1)
        return out, mask

    raise ValueError(f"Unknown defect_type: {defect_type}")


def compute_roc_curve(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (fpr, tpr) curve sorted by ascending fpr without sklearn."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = (np.asarray(labels).ravel() > 0).astype(np.int32)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tps = np.cumsum(y_sorted)
    fps = np.cumsum(1 - y_sorted)

    # Keep only distinct score thresholds plus endpoints
    distinct = np.r_[np.nonzero(np.diff(s[order]))[0], len(y) - 1]
    tps = np.r_[0.0, tps[distinct]]
    fps = np.r_[0.0, fps[distinct]]
    return fps / float(n_neg), tps / float(n_pos)


def compute_auroc(scores: np.ndarray, labels: np.ndarray, max_fpr: float | None = None) -> float:
    """Compute AUROC or normalized partial AUROC (FPR <= max_fpr)."""
    fpr, tpr = compute_roc_curve(scores, labels)
    if max_fpr is None:
        return float(np.trapz(tpr, fpr))

    # Interpolate at max_fpr
    mask = fpr <= max_fpr
    f_sub = fpr[mask]
    t_sub = tpr[mask]
    if f_sub[-1] < max_fpr:
        t_end = float(np.interp(max_fpr, fpr, tpr))
        f_sub = np.r_[f_sub, max_fpr]
        t_sub = np.r_[t_sub, t_end]
    area = float(np.trapz(t_sub, f_sub))
    # McClish standardization maps [0.5 * max_fpr^2, max_fpr] -> [0.5, 1.0]
    min_area = 0.5 * (max_fpr ** 2)
    max_area = max_fpr
    if max_area <= min_area:
        return 0.5
    return float(np.clip(0.5 * (1.0 + (area - min_area) / (max_area - min_area)), 0.0, 1.0))


def compute_fpr_at_tpr(scores: np.ndarray, labels: np.ndarray, target_tpr: float = 0.95) -> float:
    """Compute False Positive Rate at given True Positive Rate."""
    fpr, tpr = compute_roc_curve(scores, labels)
    idx = np.searchsorted(tpr, target_tpr, side="left")
    if idx >= len(fpr):
        return 1.0
    if idx == 0:
        return float(fpr[0])
    # Linear interpolation
    t0, t1 = tpr[idx - 1], tpr[idx]
    f0, f1 = fpr[idx - 1], fpr[idx]
    if t1 <= t0:
        return float(f1)
    alpha = (target_tpr - t0) / (t1 - t0)
    return float(f0 + alpha * (f1 - f0))


def compute_pro(score_maps: list[np.ndarray], gt_masks: list[np.ndarray], max_fpr: float = 0.30, num_thresholds: int = 80) -> float:
    """Compute Per-Region Overlap (PRO) AUC up to FPR <= max_fpr."""
    all_scores = np.concatenate([m.ravel() for m in score_maps])
    all_gts = np.concatenate([g.ravel() > 0 for g in gt_masks])
    neg_scores = all_scores[~all_gts]
    if len(neg_scores) == 0:
        return 0.0

    # Extract connected components across all GT masks
    regions: list[tuple[int, np.ndarray]] = []
    for idx, gt in enumerate(gt_masks):
        labeled, n_comp = ndimage.label(gt > 0)
        for cid in range(1, n_comp + 1):
            regions.append((idx, labeled == cid))
    if not regions:
        return 0.0

    lo, hi = float(all_scores.min()), float(all_scores.max())
    thresholds = np.linspace(hi, lo, num_thresholds)
    fprs = []
    pros = []
    for th in thresholds:
        fpr = float((neg_scores >= th).mean())
        overlaps = [float((score_maps[idx][comp] >= th).mean()) for idx, comp in regions]
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))

    fprs_arr = np.asarray(fprs)
    pros_arr = np.asarray(pros)
    order = np.argsort(fprs_arr)
    fprs_arr = fprs_arr[order]
    pros_arr = pros_arr[order]

    mask = fprs_arr <= max_fpr
    if not mask.any():
        return 0.0
    f_sub = fprs_arr[mask]
    p_sub = pros_arr[mask]
    if f_sub[-1] < max_fpr and len(fprs_arr) > len(f_sub):
        p_end = float(np.interp(max_fpr, fprs_arr, pros_arr))
        f_sub = np.r_[f_sub, max_fpr]
        p_sub = np.r_[p_sub, p_end]
    if f_sub[0] > 0.0:
        f_sub = np.r_[0.0, f_sub]
        p_sub = np.r_[0.0, p_sub]
    return float(np.trapz(p_sub, f_sub) / max_fpr)


def compute_rank_consistency(scores_low: np.ndarray, scores_high: np.ndarray) -> dict[str, float]:
    """Compute Kendall's tau and Spearman rho between degraded and full-budget scores."""
    a = np.asarray(scores_low, dtype=np.float64).ravel()
    b = np.asarray(scores_high, dtype=np.float64).ravel()
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return {"kendall_tau": 0.0, "spearman_rho": 0.0}
    tau, _ = stats.kendalltau(a, b)
    rho, _ = stats.spearmanr(a, b)
    return {
        "kendall_tau": round(float(0.0 if np.isnan(tau) else tau), 4),
        "spearman_rho": round(float(0.0 if np.isnan(rho) else rho), 4),
    }


def evaluate_anomaly_metrics(
    score_maps: list[np.ndarray],
    gt_masks: list[np.ndarray],
) -> dict[str, Any]:
    """Compute full suite of top-venue UAD metrics on a list of (score_map, gt_mask)."""
    flat_s = np.concatenate([m.ravel() for m in score_maps])
    flat_y = np.concatenate([(g.ravel() > 0).astype(np.uint8) for g in gt_masks])
    return {
        "auroc": round(compute_auroc(flat_s, flat_y, max_fpr=None), 4),
        "pauroc_05": round(compute_auroc(flat_s, flat_y, max_fpr=0.05), 4),
        "fpr_at_95tpr": round(compute_fpr_at_tpr(flat_s, flat_y, 0.95), 4),
        "pro_30": round(compute_pro(score_maps, gt_masks, max_fpr=0.30), 4),
    }
