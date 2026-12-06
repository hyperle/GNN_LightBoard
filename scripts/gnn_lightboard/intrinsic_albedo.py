#!/usr/bin/env python3
"""Closed-Loop Multi-View Intrinsic Albedo Decomposition + DINOv2 Verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def warp_panel_view(image: np.ndarray, quad: np.ndarray, out_w: int = 1500, out_h: int = 1000) -> np.ndarray:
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


def decompose_intrinsic_albedo(aligned_views: list[np.ndarray], lower_quantile: float = 25.0) -> dict[str, Any]:
    """Decompose K aligned BGR views into view-invariant Albedo R(x) and Glare G_k(x)."""
    if not aligned_views:
        raise ValueError("Need at least 1 aligned view")
    stack = np.stack([v.astype(np.float32) for v in aligned_views], axis=0)
    if stack.shape[0] == 1:
        return {
            "albedo": aligned_views[0].copy(),
            "glare_layers": [np.zeros_like(aligned_views[0])],
            "glare_energy_per_view": [0.0],
        }

    medians = np.maximum(np.median(stack, axis=(1, 2, 3), keepdims=True), 1.0)
    ref_med = float(np.median(medians))
    scales = medians / ref_med
    norm_stack = stack / scales

    albedo_f = np.percentile(norm_stack, lower_quantile, axis=0)
    albedo_u8 = np.clip(albedo_f, 0, 255).astype(np.uint8)

    glare_layers: list[np.ndarray] = []
    glare_energies: list[float] = []
    for k in range(stack.shape[0]):
        glare_k = np.maximum(0.0, stack[k] - albedo_f * float(scales[k, 0, 0, 0]))
        glare_layers.append(np.clip(glare_k, 0, 255).astype(np.uint8))
        glare_energies.append(round(float(glare_k.mean()), 3))

    return {
        "albedo": albedo_u8,
        "glare_layers": glare_layers,
        "glare_energy_per_view": glare_energies,
    }
