#!/usr/bin/env python3
"""V7 Direction 2: Multi-View Homography Intrinsic Decomposition.

Decomposes K homography-aligned observations of the same physical PV panel
(row, col) into:
  - R(x): View-invariant intrinsic reflectance / albedo layer (retains real defects)
  - G_t(x): View-dependent additive specular glare layer (isolated & suppressed)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def warp_panel_view(image: np.ndarray, quad: np.ndarray, out_w: int = 600, out_h: int = 400) -> np.ndarray:
    """Rectify a panel quad [tl, tr, br, bl] to canonical (out_h, out_w, 3) BGR."""
    pts = np.asarray(quad, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).ravel()
    ordered = np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)],
    ], dtype=np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(image, M, (out_w, out_h), flags=cv2.INTER_LINEAR)


def decompose_intrinsic_glare(aligned_views: list[np.ndarray], lower_quantile: float = 25.0) -> dict[str, Any]:
    """Decompose aligned BGR views into view-invariant Albedo R and per-view Glare G_k."""
    if not aligned_views:
        raise ValueError("Need at least 1 aligned view")
    stack = np.stack([v.astype(np.float32) for v in aligned_views], axis=0)  # (K, H, W, 3)
    if stack.shape[0] == 1:
        zero_g = np.zeros_like(stack[0], dtype=np.uint8)
        return {
            "albedo": aligned_views[0].copy(),
            "glare_layers": [zero_g],
            "glare_energy_per_view": [0.0],
        }

    # Normalize mild global exposure differences across frames using median luminance
    medians = np.maximum(np.median(stack, axis=(1, 2, 3), keepdims=True), 1.0)
    ref_med = float(np.median(medians))
    scales = medians / ref_med
    norm_stack = stack / scales

    # Specular glare is additive positive energy (I_t = R * s_t + G_t, G_t >= 0).
    # Lower-envelope percentile recovers the view-invariant albedo R(x).
    albedo_f = np.percentile(norm_stack, lower_quantile, axis=0)
    albedo_u8 = np.clip(albedo_f, 0, 255).astype(np.uint8)

    glare_layers: list[np.ndarray] = []
    glare_energies: list[float] = []
    for k in range(stack.shape[0]):
        recon_k = albedo_f * float(scales[k, 0, 0, 0])
        glare_k = np.maximum(0.0, stack[k] - recon_k)
        glare_layers.append(np.clip(glare_k, 0, 255).astype(np.uint8))
        glare_energies.append(round(float(glare_k.mean()), 3))

    return {
        "albedo": albedo_u8,
        "glare_layers": glare_layers,
        "glare_energy_per_view": glare_energies,
    }


def render_intrinsic_comparison(
    glare_frame: np.ndarray,
    albedo: np.ndarray,
    glare_layer: np.ndarray,
    out_path: Path,
    title: str = "Multi-View Intrinsic Decomposition",
) -> None:
    """Save side-by-side Original | Albedo R(x) | Separated Glare G(x) strip."""
    h, w = albedo.shape[:2]
    f0 = cv2.resize(glare_frame, (w, h))
    g_vis = cv2.applyColorMap(cv2.cvtColor(glare_layer, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO)

    cv2.putText(f0, "1. Raw View (With Glare)", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)
    cv2.putText(albedo, "2. Intrinsic Albedo R(x)", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
    cv2.putText(g_vis, "3. Separated Glare G(x)", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2)

    strip = np.hstack([f0, albedo, g_vis])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
