#!/usr/bin/env python3
"""Dual-mode pure-vision local topological mapper for UAV PV inspection.

Maintains a 2D panel grid (row, col) across a continuous overlapping UAV image
sequence without GPS/RTK or camera calibration, supporting:
  1. known_grid: constrained to a known (total_rows, total_cols) array
  2. open_traversal: dynamically expands from (0, 0) and normalizes into a table

Tracks per-panel inspection state (unvisited / inspected / needs_recheck) and
recommends the next panel to inspect.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import extract_panels as ep
import panel_grid as pg


VALID_MODES = ("known_grid", "open_traversal")
VALID_STATUSES = ("unvisited", "inspected", "needs_recheck")


@dataclass
class MapCell:
    """State of a single physical PV panel at topological coordinate (row, col)."""

    row: int
    col: int
    status: str = "unvisited"
    observations: list[dict[str, Any]] = field(default_factory=list)
    best_frame: str | None = None
    best_score: float = -1.0
    thumb_gray: np.ndarray | None = None  # 64x64 rectified thumbnail for appearance check
    defect_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "col": self.col,
            "physical_id": f"R{self.row:02d}_C{self.col:02d}",
            "status": self.status,
            "best_frame": self.best_frame,
            "observation_count": len(self.observations),
            "observations": self.observations,
            "defect_summary": self.defect_summary,
        }


def _rectify_thumb(image: np.ndarray, quad: np.ndarray, size: int = 64) -> np.ndarray:
    """Warp a panel quad into a normalized grayscale thumbnail for NCC matching."""
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ep.order_quad(quad).astype(np.float32), dst)
    patch = cv2.warpPerspective(image, M, (size, size), flags=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    std = float(gray.std())
    if std > 1e-5:
        gray = (gray - float(gray.mean())) / std
    return gray


def _ncc_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Zero-mean normalized cross-correlation in [-1, 1]."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    denom = float(a.size)
    return float(np.sum(a * b) / max(denom, 1.0))


def _estimate_interframe_grid_shift(
    prev_img: np.ndarray,
    prev_grid: pg.FrameGridResult,
    curr_img: np.ndarray,
    curr_grid: pg.FrameGridResult,
    prev_anchor_rc: tuple[int, int],
    cells: dict[tuple[int, int], MapCell],
    curr_anchor_thumb: np.ndarray | None,
) -> tuple[int, int, dict[str, Any]]:
    """Estimate integer (step_r, step_c) from prev_anchor_rc to curr_anchor_rc.

    Combines SIFT/ORB homography displacement with rectified-panel NCC
    verification against existing map cells to guard against repetitive cell
    grid aliasing.
    """
    diag: dict[str, Any] = {"method": "fallback_zero", "inliers": 0, "ncc": 0.0}
    if prev_grid.homography_img_to_grid is None or curr_grid.homography_img_to_grid is None:
        return 0, 0, diag

    # Resize to max 800px for fast feature matching
    scale_p = min(1.0, 800.0 / max(prev_img.shape[:2]))
    scale_c = min(1.0, 800.0 / max(curr_img.shape[:2]))
    p_small = cv2.resize(prev_img, (0, 0), fx=scale_p, fy=scale_p) if scale_p < 1.0 else prev_img
    c_small = cv2.resize(curr_img, (0, 0), fx=scale_c, fy=scale_c) if scale_c < 1.0 else curr_img

    gray_p = cv2.cvtColor(p_small, cv2.COLOR_BGR2GRAY)
    gray_c = cv2.cvtColor(c_small, cv2.COLOR_BGR2GRAY)

    # Prefer SIFT if available in cv2, else ORB
    if hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=1200)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=1500)
        norm = cv2.NORM_HAMMING

    kp_p, des_p = det.detectAndCompute(gray_p, None)
    kp_c, des_c = det.detectAndCompute(gray_c, None)

    cand_dc, cand_dr = 0.0, 0.0
    inliers = 0
    if des_p is not None and des_c is not None and len(kp_p) >= 8 and len(kp_c) >= 8:
        matcher = cv2.BFMatcher(norm)
        raw_matches = matcher.knnMatch(des_c, des_p, k=2)
        good = []
        for pair in raw_matches:
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
                good.append(pair[0])

        if len(good) >= 8:
            src_pts = np.float32([kp_c[m.queryIdx].pt for m in good]) / scale_c
            dst_pts = np.float32([kp_p[m.trainIdx].pt for m in good]) / scale_p
            H_c2p, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 12.0)
            if H_c2p is not None and mask is not None:
                inliers = int(mask.sum())
                # Sanity check homography determinant (avoid degenerate warps)
                det_val = float(np.linalg.det(H_c2p[:2, :2]))
                if inliers >= 8 and 0.25 < abs(det_val) < 4.0:
                    curr_anchor = curr_grid.panels[curr_grid.anchor_index]
                    curr_center_img = curr_anchor.quad.mean(axis=0).reshape(1, 1, 2).astype(np.float32)
                    mapped_in_prev_img = cv2.perspectiveTransform(curr_center_img, H_c2p)
                    mapped_in_prev_grid = cv2.perspectiveTransform(
                        mapped_in_prev_img, prev_grid.homography_img_to_grid.astype(np.float32)
                    ).reshape(2)
                    cand_dc = float(mapped_in_prev_grid[0] - 0.5)
                    cand_dr = float(mapped_in_prev_grid[1] - 0.5)
                    diag["method"] = "homography"
                    diag["raw_shift"] = [round(cand_dr, 3), round(cand_dc, 3)]

    base_dr = int(round(cand_dr))
    base_dc = int(round(cand_dc))
    diag["inliers"] = inliers

    # Appearance verification & fingerprint relocalization against known map cells
    best_dr, best_dc = base_dr, base_dc
    if curr_anchor_thumb is not None:
        pr, pc = prev_anchor_rc
        best_ncc = -1.0
        best_reloc_rc = None
        for (cr, cc), cell in cells.items():
            if cell.thumb_gray is None:
                continue
            if abs(cr - pr) + abs(cc - pc) > 2:
                continue
            sim = _ncc_similarity(curr_anchor_thumb, cell.thumb_gray)
            if sim > best_ncc:
                best_ncc = sim
                best_reloc_rc = (cr, cc)
        if best_reloc_rc is not None and (best_ncc >= 0.92 or (inliers < 10 and best_ncc >= 0.86)):
            best_dr = best_reloc_rc[0] - pr
            best_dc = best_reloc_rc[1] - pc
            diag["method"] = "homography+fingerprint_reloc"
        diag["ncc"] = round(float(best_ncc), 4)

    return best_dr, best_dc, diag


class LocalTopologicalMapper:
    """Tracks panel (row, col) coordinates and inspection state across a sequence."""

    def __init__(
        self,
        mode: str = "open_traversal",
        total_rows: int | None = None,
        total_cols: int | None = None,
        start_row: int = 0,
        start_col: int = 0,
        snake_direction: int = 1,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode}. Expected one of {VALID_MODES}")
        if mode == "known_grid":
            if not total_rows or not total_cols or total_rows <= 0 or total_cols <= 0:
                raise ValueError("known_grid mode requires positive total_rows and total_cols")
        self.mode = mode
        self.total_rows = total_rows
        self.total_cols = total_cols
        self.start_row = start_row
        self.start_col = start_col
        self.snake_direction = 1 if snake_direction >= 0 else -1

        self.cells: dict[tuple[int, int], MapCell] = {}
        if self.mode == "known_grid":
            for r in range(total_rows):  # type: ignore[arg-type]
                for c in range(total_cols):  # type: ignore[arg-type]
                    self.cells[(r, c)] = MapCell(row=r, col=c, status="unvisited")

        self.frame_logs: list[dict[str, Any]] = []
        self.path: list[tuple[int, int]] = []
        self._recent_keyframes: list[tuple[np.ndarray, pg.FrameGridResult, tuple[int, int]]] = []
        self._prev_img: np.ndarray | None = None
        self._prev_grid: pg.FrameGridResult | None = None
        self._prev_anchor_rc: tuple[int, int] | None = None

    def _in_bounds(self, r: int, c: int) -> bool:
        if self.mode != "known_grid":
            return True
        return 0 <= r < self.total_rows and 0 <= c < self.total_cols  # type: ignore[operator]

    def process_frame(
        self,
        frame_name: str,
        image: np.ndarray,
        grid_result: pg.FrameGridResult | None = None,
        defect_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register one frame into the topological map and update panel states."""
        frame_idx = len(self.frame_logs)
        if grid_result is None:
            grid_result = pg.extract_frame_grid(image)

        if grid_result.status != "ok" or grid_result.anchor_index is None:
            log = {
                "frame_idx": frame_idx,
                "frame_name": frame_name,
                "status": grid_result.status,
                "anchor_rc": None,
                "observed_panels": [],
                "next_target": self.recommend_next_target(),
            }
            self.frame_logs.append(log)
            return log

        anchor_obs = grid_result.panels[grid_result.anchor_index]
        anchor_thumb = _rectify_thumb(image, anchor_obs.quad)

        if self._prev_anchor_rc is None:
            curr_r, curr_c = self.start_row, self.start_col
            shift_diag = {"method": "initial_anchor", "inliers": 0, "ncc": 1.0}
        else:
            # Sliding-window keyframe consensus: evaluate against recent keyframes (up to 3)
            # and pick the estimate with strongest geometric inliers + appearance verification.
            best_score = -1e9
            curr_r, curr_c = self._prev_anchor_rc
            shift_diag = {"method": "fallback_zero", "inliers": 0, "ncc": 0.0}
            for kf_img, kf_grid, kf_rc in reversed(self._recent_keyframes[-3:]):
                sr, sc, s_diag = _estimate_interframe_grid_shift(
                    kf_img, kf_grid, image, grid_result, kf_rc, self.cells, anchor_thumb
                )
                score = s_diag.get("inliers", 0) + 100.0 * max(0.0, s_diag.get("ncc", 0.0))
                if "fingerprint_reloc" in s_diag.get("method", ""):
                    score += 50.0
                if score > best_score:
                    best_score = score
                    curr_r = kf_rc[0] + sr
                    curr_c = kf_rc[1] + sc
                    shift_diag = s_diag
            if self.mode == "known_grid":
                curr_r = max(0, min(self.total_rows - 1, curr_r))  # type: ignore[operator]
                curr_c = max(0, min(self.total_cols - 1, curr_c))  # type: ignore[operator]

        self.path.append((curr_r, curr_c))
        observed_records: list[dict[str, Any]] = []

        for obs in grid_result.panels:
            gr = curr_r + obs.rel_row
            gc = curr_c + obs.rel_col
            if not self._in_bounds(gr, gc):
                continue

            if (gr, gc) not in self.cells:
                self.cells[(gr, gc)] = MapCell(row=gr, col=gc, status="unvisited")
            cell = self.cells[(gr, gc)]

            obs_rec = {
                "frame_idx": frame_idx,
                "frame_name": frame_name,
                "is_complete": obs.is_complete,
                "area_fraction": round(obs.area_fraction, 4),
                "coverage": round(obs.grid_cell_coverage, 4),
                "is_anchor": obs.is_anchor,
            }
            cell.observations.append(obs_rec)

            if obs.is_complete:
                if obs.selection_score >= cell.best_score:
                    cell.best_score = obs.selection_score
                    cell.best_frame = frame_name
                    cell.thumb_gray = anchor_thumb if obs.is_anchor else _rectify_thumb(image, obs.quad)
                if defect_info and obs.is_anchor:
                    cell.defect_summary = defect_info
                    if defect_info.get("needs_recheck", False):
                        cell.status = "needs_recheck"
                    else:
                        cell.status = "inspected"
                elif cell.status == "unvisited":
                    cell.status = "inspected"

            observed_records.append({
                "row": gr,
                "col": gc,
                "physical_id": f"R{gr:02d}_C{gc:02d}",
                "is_complete": obs.is_complete,
                "status": cell.status,
                "quad": np.round(obs.quad, 2).tolist(),
            })

        self._prev_img = image
        self._prev_grid = grid_result
        self._prev_anchor_rc = (curr_r, curr_c)
        self._recent_keyframes.append((image, grid_result, (curr_r, curr_c)))
        if len(self._recent_keyframes) > 5:
            self._recent_keyframes.pop(0)

        next_target = self.recommend_next_target((curr_r, curr_c))
        log = {
            "frame_idx": frame_idx,
            "frame_name": frame_name,
            "status": "ok",
            "anchor_rc": [curr_r, curr_c],
            "anchor_physical_id": f"R{curr_r:02d}_C{curr_c:02d}",
            "shift_diag": shift_diag,
            "boundary_flags": grid_result.boundary_flags,
            "observed_panels": observed_records,
            "next_target": next_target,
        }
        self.frame_logs.append(log)
        return log

    def recommend_next_target(self, current_rc: tuple[int, int] | None = None) -> dict[str, Any] | None:
        """Select the next panel to inspect (needs_recheck first, then unvisited)."""
        if current_rc is None:
            current_rc = self._prev_anchor_rc or (self.start_row, self.start_col)
        cr, cc = current_rc

        recheck = [c for c in self.cells.values() if c.status == "needs_recheck"]
        unvisited = [c for c in self.cells.values() if c.status == "unvisited"]
        candidates = recheck if recheck else unvisited
        if not candidates:
            return None

        reason = "needs_recheck" if recheck else "unvisited_neighbor"
        # Prioritize same-row neighbors along snake direction, then Manhattan distance
        def _sort_key(cell: MapCell) -> tuple[int, int, int]:
            dr = cell.row - cr
            dc = cell.col - cc
            dist = abs(dr) + abs(dc)
            same_row_penalty = 0 if dr == 0 else 1
            return (same_row_penalty, dist, abs(dr))

        target = min(candidates, key=_sort_key)
        dr = target.row - cr
        dc = target.col - cc
        dirs = []
        if dr < 0:
            dirs.append(f"UP({abs(dr)})")
        elif dr > 0:
            dirs.append(f"DOWN({abs(dr)})")
        if dc < 0:
            dirs.append(f"LEFT({abs(dc)})")
        elif dc > 0:
            dirs.append(f"RIGHT({abs(dc)})")
        return {
            "target_row": target.row,
            "target_col": target.col,
            "target_physical_id": f"R{target.row:02d}_C{target.col:02d}",
            "delta_row": dr,
            "delta_col": dc,
            "direction": "+".join(dirs) if dirs else "STAY",
            "reason": reason,
        }

    def normalized_table(self) -> dict[str, Any]:
        """Return a 0-indexed row-column table of all discovered cells."""
        if not self.cells:
            return {"mode": self.mode, "rows": 0, "cols": 0, "cells": []}
        min_r = 0 if self.mode == "known_grid" else min(r for r, _ in self.cells)
        min_c = 0 if self.mode == "known_grid" else min(c for _, c in self.cells)
        max_r = (self.total_rows - 1) if self.mode == "known_grid" else max(r for r, _ in self.cells)  # type: ignore[operator]
        max_c = (self.total_cols - 1) if self.mode == "known_grid" else max(c for _, c in self.cells)  # type: ignore[operator]

        table_cells = []
        counts = {"unvisited": 0, "inspected": 0, "needs_recheck": 0}
        for (r, c), cell in sorted(self.cells.items()):
            counts[cell.status] = counts.get(cell.status, 0) + 1
            d = cell.to_dict()
            d["norm_row"] = r - min_r
            d["norm_col"] = c - min_c
            table_cells.append(d)

        return {
            "mode": self.mode,
            "rows": int(max_r - min_r + 1),
            "cols": int(max_c - min_c + 1),
            "row_offset": int(min_r),
            "col_offset": int(min_c),
            "status_counts": counts,
            "cells": table_cells,
        }


def render_map_overlay(
    image: np.ndarray,
    frame_log: dict[str, Any],
    mapper: LocalTopologicalMapper,
) -> np.ndarray:
    """Render side-by-side camera frame + live 2D topological grid map."""
    h, w = image.shape[:2]
    scale = min(1.0, 900.0 / max(h, w))
    left = cv2.resize(image, (int(round(w * scale)), int(round(h * scale))))
    lh, lw = left.shape[:2]

    status_colors = {
        "inspected": (60, 200, 80),       # green
        "unvisited": (180, 180, 180),     # gray
        "needs_recheck": (0, 140, 255),   # orange
    }

    for rec in frame_log.get("observed_panels", []):
        pts = np.round(np.array(rec["quad"], dtype=np.float32) * scale).astype(np.int32)
        color = status_colors.get(rec["status"], (255, 255, 0))
        thickness = 3 if rec["is_complete"] else 2
        cv2.polylines(left, [pts], True, color, thickness)
        cx, cy = pts.mean(axis=0).astype(int)
        tag = f"({rec['row']},{rec['col']})"
        if not rec["is_complete"]:
            tag += "*"
        cv2.putText(left, tag, (cx - 35, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(left, tag, (cx - 35, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Right panel: 2D topological grid map
    map_w = max(360, lh)
    right = np.full((lh, map_w, 3), 24, dtype=np.uint8)
    table = mapper.normalized_table()
    rows = max(1, table["rows"])
    cols = max(1, table["cols"])
    r_off, c_off = table["row_offset"], table["col_offset"]

    pad = 50
    cell_size = max(24, min((map_w - 2 * pad) // cols, (lh - 2 * pad - 60) // rows, 90))
    grid_w = cols * cell_size
    grid_h = rows * cell_size
    ox = (map_w - grid_w) // 2
    oy = 60 + (lh - 60 - grid_h) // 2

    for cdict in table["cells"]:
        nr, nc = cdict["norm_row"], cdict["norm_col"]
        x0 = ox + nc * cell_size
        y0 = oy + nr * cell_size
        color = status_colors.get(cdict["status"], (180, 180, 180))
        cv2.rectangle(right, (x0 + 2, y0 + 2), (x0 + cell_size - 2, y0 + cell_size - 2), color, -1)
        cv2.rectangle(right, (x0 + 2, y0 + 2), (x0 + cell_size - 2, y0 + cell_size - 2), (40, 40, 40), 1)
        label = f"{cdict['row']},{cdict['col']}"
        cv2.putText(right, label, (x0 + 6, y0 + cell_size // 2 + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (15, 15, 15), 1)

    # Highlight current UAV position
    if frame_log.get("anchor_rc") is not None:
        ar, ac = frame_log["anchor_rc"]
        ax = ox + (ac - c_off) * cell_size + cell_size // 2
        ay = oy + (ar - r_off) * cell_size + cell_size // 2
        cv2.circle(right, (ax, ay), max(6, cell_size // 5), (255, 255, 255), 2)

    # Highlight next target
    nxt = frame_log.get("next_target")
    if nxt is not None:
        tr, tc = nxt["target_row"], nxt["target_col"]
        tx = ox + (tc - c_off) * cell_size + cell_size // 2
        ty = oy + (tr - r_off) * cell_size + cell_size // 2
        cv2.circle(right, (tx, ty), max(6, cell_size // 4), (0, 255, 255), 2)
        next_txt = f"Next: ({tr},{tc}) {nxt['direction']}"
    else:
        next_txt = "Next: DONE"

    counts = table["status_counts"]
    header1 = f"Mode: {mapper.mode} | Frame: {frame_log['frame_name']}"
    header2 = f"Inspected:{counts['inspected']} Unvisited:{counts['unvisited']} Recheck:{counts['needs_recheck']}"
    cv2.putText(right, header1, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1)
    cv2.putText(right, header2, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 230, 180), 1)
    cv2.putText(right, next_txt, (12, lh - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    return np.hstack([left, right])


def save_map_artifacts(output_dir: Path, mapper: LocalTopologicalMapper) -> dict[str, Any]:
    """Persist topological map table and per-frame logs to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    table = mapper.normalized_table()
    summary = {
        "mode": mapper.mode,
        "total_frames": len(mapper.frame_logs),
        "table": table,
        "frame_logs": mapper.frame_logs,
    }
    (output_dir / "topo_map.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
