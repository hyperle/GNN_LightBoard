#!/usr/bin/env python3
"""Single-frame multi-panel detection and canonical grid recovery.

Detects all visible photovoltaic panels (complete interior panels and
border-touching partial neighbor panels) in a UAV frame, estimates a local
panel-plane homography, and assigns relative grid coordinates (dr, dc)
around the primary anchor panel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

import extract_panels as ep


@dataclass
class PanelObservation:
    """One detected panel (complete or partial) in a single frame."""

    quad: np.ndarray  # (4, 2) float32 in image pixel coordinates [tl, tr, br, bl]
    is_complete: bool
    rel_row: int
    rel_col: int
    grid_center: tuple[float, float]  # (col_coord, row_coord) in anchor-panel units
    area_fraction: float
    grid_cell_coverage: float
    selection_score: float = 0.0
    is_anchor: bool = False


@dataclass
class FrameGridResult:
    """Grid recovery output for a single UAV image."""

    image_shape: tuple[int, int]
    homography_img_to_grid: np.ndarray | None
    anchor_index: int | None
    panels: list[PanelObservation] = field(default_factory=list)
    boundary_flags: dict[str, bool] = field(default_factory=dict)
    status: str = "ok"


def _quad_overlap(quad_a: np.ndarray, quad_b: np.ndarray, shape: tuple[int, int]) -> tuple[float, float]:
    """Compute (IoU, containment=inter/min_area) between two 4-point quads."""
    h, w = shape[:2]
    scale = min(1.0, 320.0 / max(h, w))
    rw, rh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    mask_a = np.zeros((rh, rw), dtype=np.uint8)
    mask_b = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(mask_a, [np.round(quad_a * scale).astype(np.int32)], 1)
    cv2.fillPoly(mask_b, [np.round(quad_b * scale).astype(np.int32)], 1)
    area_a = int((mask_a > 0).sum())
    area_b = int((mask_b > 0).sum())
    inter = int(np.logical_and(mask_a > 0, mask_b > 0).sum())
    union = int(np.logical_or(mask_a > 0, mask_b > 0).sum())
    iou = float(inter / union) if union > 0 else 0.0
    containment = float(inter / max(1, min(area_a, area_b)))
    return iou, containment


def detect_complete_panels(
    image: np.ndarray,
    min_area: float = 0.025,
    camera: dict | None = None,
    shape_reference: float = 1.0,
    iou_threshold: float = 0.35,
) -> list[dict[str, Any]]:
    """Detect all non-overlapping complete separator-region panels in an image."""
    h, w = image.shape[:2]
    b, g, r = [ch.astype(np.int16) for ch in cv2.split(image)]
    kernels = ((3, 3), (5, 3), (3, 5), (5, 5), (7, 5), (5, 7), (7, 7))
    proposals: list[dict[str, Any]] = []

    for color_threshold in (8, 12, 16):
        blue = ((b - r > color_threshold) & (b - g > -3) & (b > 40) & (r < 225)).astype(np.uint8)
        for kx, ky in kernels:
            mask = cv2.morphologyEx(blue * 255, cv2.MORPH_CLOSE, np.ones((ky, kx), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < h * w * max(min_area, 0.02):
                    continue
                x, y, cw, ch = cv2.boundingRect(contour)
                if min(x, y) <= 2 or x + cw >= w - 2 or y + ch >= h - 2:
                    continue
                quad = ep.quad_from_contour(contour)
                if quad is None:
                    continue
                fill = area / max(cv2.contourArea(quad), 1.0)
                if fill < 0.82:
                    continue
                quad = ep.refine_quad(contour, quad)
                if (quad.min(axis=0) <= 1).any() or quad[:, 0].max() >= w - 1 or quad[:, 1].max() >= h - 1:
                    continue
                ratio, ratio_info = ep.estimate_aspect_ratio(image.shape, quad, camera)
                shape_error = min(
                    abs(math.log(max(ratio, 1e-4) / shape_reference)),
                    abs(math.log(max(ratio, 1e-4) * shape_reference)),
                )
                if shape_error > 0.45:
                    continue
                score = (area / (h * w)) * math.exp(-4.0 * shape_error)
                proposals.append({
                    "quad": quad,
                    "area_fraction": float(area / (h * w)),
                    "mask_fill": round(fill, 5),
                    "selection_score": float(score),
                    "selection_shape_error": float(shape_error),
                    "selection_ratio_method": ratio_info["method"],
                })

    # Fallback to extract_panels single-best if multi-panel sweep found nothing
    if not proposals:
        fallback, _ = ep.separator_region_candidates(image, min_area, camera, shape_reference)
        proposals.extend(fallback)

    proposals.sort(key=lambda item: -item["selection_score"])
    kept: list[dict[str, Any]] = []
    for prop in proposals:
        overlaps = [_quad_overlap(prop["quad"], prev["quad"], image.shape) for prev in kept]
        if any(iou > iou_threshold or cont > 0.55 for iou, cont in overlaps):
            continue
        kept.append(prop)
    return kept


def _compute_panel_homography(anchor_quad: np.ndarray) -> np.ndarray:
    """Compute homography mapping anchor_quad [tl, tr, br, bl] -> unit square [0, 1]^2."""
    dst = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    src = ep.order_quad(anchor_quad).astype(np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def _blue_pv_mask(image: np.ndarray, color_threshold: int = 10) -> np.ndarray:
    """Binary mask of blue photovoltaic cell regions."""
    b, g, r = [ch.astype(np.int16) for ch in cv2.split(image)]
    blue = ((b - r > color_threshold) & (b - g > -3) & (b > 40) & (r < 225)).astype(np.uint8) * 255
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return blue


def _detect_border_neighbors(
    image: np.ndarray,
    H_img_to_grid: np.ndarray,
    occupied_cells: set[tuple[int, int]],
    min_cell_coverage: float = 0.08,
) -> tuple[list[PanelObservation], dict[str, bool]]:
    """Detect partial neighbor panels in the 8-neighborhood around occupied cells.

    Also checks whether adjacent cells have near-zero PV blue coverage, which
    indicates an array edge (boundary_flags).
    """
    h, w = image.shape[:2]
    blue_mask = _blue_pv_mask(image)
    # Build a canonical grid canvas spanning [-1.5, 2.5] x [-1.5, 2.5] in panel units
    # at 100 px per unit panel so we can measure exact cell coverage & contours.
    px_per_unit = 100.0
    g_min, g_max = -1.5, 2.5
    canvas_size = int(round((g_max - g_min) * px_per_unit))  # 400x400
    T_shift = np.array([
        [px_per_unit, 0.0, -g_min * px_per_unit],
        [0.0, px_per_unit, -g_min * px_per_unit],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    M = T_shift @ H_img_to_grid.astype(np.float64)

    warped_blue = cv2.warpPerspective(blue_mask, M, (canvas_size, canvas_size), flags=cv2.INTER_NEAREST)
    # Also warp an all-ones image mask to know which grid cells are actually inside the camera FOV
    fov_mask = np.full((h, w), 255, dtype=np.uint8)
    warped_fov = cv2.warpPerspective(fov_mask, M, (canvas_size, canvas_size), flags=cv2.INTER_NEAREST)

    H_inv = np.linalg.inv(H_img_to_grid.astype(np.float64))
    partial_obs: list[PanelObservation] = []
    boundary_flags = {"top": False, "bottom": False, "left": False, "right": False}

    # Check 4-connected neighbors around (0, 0) (and any other occupied complete cell)
    candidate_offsets = [(-1, 0, "top"), (1, 0, "bottom"), (0, -1, "left"), (0, 1, "right")]
    for dr, dc, side_name in candidate_offsets:
        if (dr, dc) in occupied_cells:
            continue
        x0 = int(round((dc - g_min) * px_per_unit))
        x1 = int(round((dc + 1.0 - g_min) * px_per_unit))
        y0 = int(round((dr - g_min) * px_per_unit))
        y1 = int(round((dr + 1.0 - g_min) * px_per_unit))
        # Clamp to canvas
        cx0, cx1 = max(0, x0), min(canvas_size, x1)
        cy0, cy1 = max(0, y0), min(canvas_size, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue

        cell_fov = warped_fov[cy0:cy1, cx0:cx1] > 0
        fov_frac = float(cell_fov.sum()) / float(px_per_unit * px_per_unit)
        if fov_frac < 0.10:
            continue

        cell_blue = (warped_blue[cy0:cy1, cx0:cx1] > 0) & cell_fov
        blue_over_unit = float(cell_blue.sum()) / float(px_per_unit * px_per_unit)
        blue_over_fov = float(cell_blue.sum()) / max(float(cell_fov.sum()), 1.0)

        # If substantial FOV is visible in this neighbor slot but almost no blue PV pixels exist,
        # we are looking at the physical edge of the PV array (e.g., concrete/ground).
        if fov_frac >= 0.12 and blue_over_fov < 0.08:
            boundary_flags[side_name] = True
            continue

        if blue_over_unit >= min_cell_coverage:
            # Project the visible portion of this grid cell back to image coordinates
            ys, xs = np.where(cell_blue)
            gx_min = (xs.min() + cx0) / px_per_unit + g_min
            gx_max = (xs.max() + cx0 + 1) / px_per_unit + g_min
            gy_min = (ys.min() + cy0) / px_per_unit + g_min
            gy_max = (ys.max() + cy0 + 1) / px_per_unit + g_min
            grid_pts = np.array([
                [gx_min, gy_min],
                [gx_max, gy_min],
                [gx_max, gy_max],
                [gx_min, gy_max],
            ], dtype=np.float32).reshape(-1, 1, 2)
            img_quad = cv2.perspectiveTransform(grid_pts, H_inv).reshape(4, 2)
            img_quad[:, 0] = np.clip(img_quad[:, 0], 0, w - 1)
            img_quad[:, 1] = np.clip(img_quad[:, 1], 0, h - 1)
            partial_obs.append(PanelObservation(
                quad=img_quad,
                is_complete=False,
                rel_row=dr,
                rel_col=dc,
                grid_center=(0.5 * (gx_min + gx_max), 0.5 * (gy_min + gy_max)),
                area_fraction=float(cv2.contourArea(img_quad) / (h * w)),
                grid_cell_coverage=blue_over_unit,
                selection_score=0.0,
                is_anchor=False,
            ))

    return partial_obs, boundary_flags


def extract_frame_grid(
    image: np.ndarray,
    min_area: float = 0.025,
    camera: dict | None = None,
    shape_reference: float = 1.0,
) -> FrameGridResult:
    """Extract complete + partial panels and recover the relative (dr, dc) grid."""
    h, w = image.shape[:2]
    complete = detect_complete_panels(
        image, min_area=min_area, camera=camera, shape_reference=shape_reference
    )
    if not complete:
        return FrameGridResult(
            image_shape=(h, w),
            homography_img_to_grid=None,
            anchor_index=None,
            panels=[],
            boundary_flags={"top": False, "bottom": False, "left": False, "right": False},
            status="no_complete_panel",
        )

    # Choose the highest-scoring (or most central) complete panel as the local anchor (0, 0)
    anchor = complete[0]
    anchor_quad = ep.order_quad(anchor["quad"])
    H_img_to_grid = _compute_panel_homography(anchor_quad)

    observations: list[PanelObservation] = []
    occupied_cells: set[tuple[int, int]] = set()

    for idx, prop in enumerate(complete):
        q = ep.order_quad(prop["quad"]).astype(np.float32)
        warped_q = cv2.perspectiveTransform(q.reshape(-1, 1, 2), H_img_to_grid).reshape(4, 2)
        cx, cy = warped_q.mean(axis=0)
        # Anchor center is ~(0.5, 0.5) -> (rel_row=0, rel_col=0)
        rel_col = int(math.floor(cx))
        rel_row = int(math.floor(cy))
        if idx == 0:
            rel_col, rel_row = 0, 0
        occupied_cells.add((rel_row, rel_col))
        observations.append(PanelObservation(
            quad=q,
            is_complete=True,
            rel_row=rel_row,
            rel_col=rel_col,
            grid_center=(float(cx), float(cy)),
            area_fraction=float(prop["area_fraction"]),
            grid_cell_coverage=1.0,
            selection_score=float(prop["selection_score"]),
            is_anchor=(idx == 0),
        ))

    partial_obs, boundary_flags = _detect_border_neighbors(
        image, H_img_to_grid, occupied_cells
    )
    observations.extend(partial_obs)
    observations.sort(key=lambda o: (o.rel_row, o.rel_col, not o.is_complete))
    anchor_idx = next((i for i, o in enumerate(observations) if o.is_anchor), 0)

    return FrameGridResult(
        image_shape=(h, w),
        homography_img_to_grid=H_img_to_grid,
        anchor_index=anchor_idx,
        panels=observations,
        boundary_flags=boundary_flags,
        status="ok",
    )
