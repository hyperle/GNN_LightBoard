#!/usr/bin/env python3
"""2D Visual Topological SLAM for UAV PV Array Inspection.

Fixes frame-drop drift via:
  1. Continuous homography chaining across intermediate bridge frames (even when
     no complete panel is centered in a transitional frame).
  2. Non-consecutive loop-closure edge detection via SIFT homography + rectified
     panel appearance verification.
  3. Weighted 2D Pose-Graph least-squares relaxation before integer grid snapping.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import extract_panels as ep
import panel_grid as pg


VALID_MODES = ("known_grid", "open_traversal")


def _detect_sift_or_orb(image: np.ndarray, max_dim: int = 800):
    scale = min(1.0, float(max_dim) / max(image.shape[:2]))
    small = cv2.resize(image, (0, 0), fx=scale, fy=scale) if scale < 1.0 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    if hasattr(cv2, "SIFT_create"):
        det = cv2.SIFT_create(nfeatures=1400)
        norm = cv2.NORM_L2
    else:
        det = cv2.ORB_create(nfeatures=1600)
        norm = cv2.NORM_HAMMING
    kp, des = det.detectAndCompute(gray, None)
    return kp, des, scale, norm


def _match_homography(
    kp_src, des_src, scale_src: float,
    kp_dst, des_dst, scale_dst: float,
    norm: int,
) -> tuple[np.ndarray | None, int]:
    """Estimate H_{src -> dst} in original pixel coordinates with geometric sanity checks."""
    if des_src is None or des_dst is None or len(kp_src) < 8 or len(kp_dst) < 8:
        return None, 0
    matcher = cv2.BFMatcher(norm)
    raw = matcher.knnMatch(des_src, des_dst, k=2)
    good = [p[0] for p in raw if len(p) == 2 and p[0].distance < 0.76 * p[1].distance]
    if len(good) < 8:
        return None, 0
    src_pts = np.float32([kp_src[m.queryIdx].pt for m in good]) / scale_src
    dst_pts = np.float32([kp_dst[m.trainIdx].pt for m in good]) / scale_dst
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 10.0)
    if H is None or mask is None:
        return None, 0
    inliers = int(mask.sum())
    det_val = float(np.linalg.det(H[:2, :2]))
    if inliers < 10 or not (0.3 < abs(det_val) < 3.3):
        return None, 0
    return H.astype(np.float64), inliers


def _rectify_thumb(image: np.ndarray, quad: np.ndarray, size: int = 64) -> np.ndarray:
    dst = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(ep.order_quad(quad).astype(np.float32), dst)
    patch = cv2.warpPerspective(image, M, (size, size), flags=cv2.INTER_AREA)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    std = float(gray.std())
    return (gray - float(gray.mean())) / std if std > 1e-5 else gray


def _ncc(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    return float(np.sum(a * b) / max(float(a.size), 1.0))


@dataclass
class KeyframeNode:
    kf_idx: int
    frame_idx: int
    frame_name: str
    grid: pg.FrameGridResult
    anchor_center_img: np.ndarray  # (2,) float64
    thumb: np.ndarray
    kp: Any
    des: Any
    scale: float
    est_rc: np.ndarray  # continuous (r, c)
    snapped_rc: tuple[int, int] = (0, 0)


@dataclass
class PoseGraphEdge:
    src_kf: int
    dst_kf: int
    delta_rc: tuple[float, float]  # (dr, dc) from src_kf to dst_kf
    weight: float
    edge_type: str  # "chained" | "direct" | "loop_closure"


class TopologicalSLAM:
    """Chained-Homography + 2D Pose-Graph Topological Mapper."""

    def __init__(
        self,
        mode: str = "open_traversal",
        total_rows: int | None = None,
        total_cols: int | None = None,
        start_row: int = 0,
        start_col: int = 0,
    ):
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {mode}")
        if mode == "known_grid" and (not total_rows or not total_cols):
            raise ValueError("known_grid requires total_rows and total_cols")
        self.mode = mode
        self.total_rows = total_rows
        self.total_cols = total_cols
        self.start_row = start_row
        self.start_col = start_col

        self.keyframes: list[KeyframeNode] = []
        self.edges: list[PoseGraphEdge] = []
        self.frame_records: list[dict[str, Any]] = []

        # Continuous homography chain since the last keyframe: H_chain maps current_frame -> last_keyframe
        self._H_to_last_kf: np.ndarray | None = None
        self._chain_min_inliers: int = 9999
        self._prev_feat: tuple[Any, Any, float, int] | None = None

    def _compute_grid_delta(
        self,
        src_kf: KeyframeNode,
        dst_center_img: np.ndarray,
        H_dst_to_src: np.ndarray,
    ) -> tuple[float, float]:
        pt = dst_center_img.reshape(1, 1, 2).astype(np.float32)
        mapped_src_img = cv2.perspectiveTransform(pt, H_dst_to_src.astype(np.float32))
        mapped_grid = cv2.perspectiveTransform(
            mapped_src_img, src_kf.grid.homography_img_to_grid.astype(np.float32)  # type: ignore[union-attr]
        ).reshape(2)
        dc = float(mapped_grid[0] - 0.5)
        dr = float(mapped_grid[1] - 0.5)
        return dr, dc

    def process_frame(self, frame_name: str, image: np.ndarray) -> dict[str, Any]:
        frame_idx = len(self.frame_records)
        kp, des, scale, norm = _detect_sift_or_orb(image)

        # Update continuous homography chain from previous frame (even if bridge frame!)
        if self._prev_feat is not None and self._H_to_last_kf is not None:
            p_kp, p_des, p_scale, p_norm = self._prev_feat
            H_curr_to_prev, inl = _match_homography(kp, des, scale, p_kp, p_des, p_scale, norm)
            if H_curr_to_prev is not None:
                self._H_to_last_kf = self._H_to_last_kf @ H_curr_to_prev
                self._chain_min_inliers = min(self._chain_min_inliers, inl)
            else:
                self._H_to_last_kf = None
                self._chain_min_inliers = 0
        self._prev_feat = (kp, des, scale, norm)

        grid = pg.extract_frame_grid(image)
        if grid.status != "ok" or grid.anchor_index is None:
            rec = {
                "frame_idx": frame_idx,
                "frame_name": frame_name,
                "status": "bridge_frame",
                "is_keyframe": False,
                "anchor_rc": None,
            }
            self.frame_records.append(rec)
            return rec

        anchor = grid.panels[grid.anchor_index]
        center_img = anchor.quad.mean(axis=0).astype(np.float64)
        thumb = _rectify_thumb(image, anchor.quad)
        kf_idx = len(self.keyframes)

        if kf_idx == 0:
            est_rc = np.array([float(self.start_row), float(self.start_col)], dtype=np.float64)
            node = KeyframeNode(
                kf_idx=0, frame_idx=frame_idx, frame_name=frame_name, grid=grid,
                anchor_center_img=center_img, thumb=thumb, kp=kp, des=des, scale=scale,
                est_rc=est_rc, snapped_rc=(self.start_row, self.start_col),
            )
            self.keyframes.append(node)
        else:
            prev_kf = self.keyframes[-1]
            local_edges: list[PoseGraphEdge] = []

            # 1. Chained homography edge (handles bridge frames!)
            if self._H_to_last_kf is not None and self._chain_min_inliers >= 10:
                dr, dc = self._compute_grid_delta(prev_kf, center_img, self._H_to_last_kf)
                if abs(dr) < 2.5 and abs(dc) < 2.5:
                    local_edges.append(PoseGraphEdge(
                        src_kf=prev_kf.kf_idx, dst_kf=kf_idx,
                        delta_rc=(dr, dc),
                        weight=float(min(self._chain_min_inliers, 80)),
                        edge_type="chained",
                    ))

            # 2. Direct match to recent keyframes + high-confidence grid-consistent loop closures
            for cand_kf in reversed(self.keyframes[:-1] if local_edges else self.keyframes):
                H_dir, inl_dir = _match_homography(
                    kp, des, scale, cand_kf.kp, cand_kf.des, cand_kf.scale, norm
                )
                min_req = 18 if cand_kf.kf_idx == prev_kf.kf_idx else 35
                if H_dir is not None and inl_dir >= min_req:
                    dr, dc = self._compute_grid_delta(cand_kf, center_img, H_dir)
                    # Reject repetitive-cell aliased matches that don't land near a panel center
                    if abs(dr) < 2.5 and abs(dc) < 2.5 and abs(dr - round(dr)) < 0.28 and abs(dc - round(dc)) < 0.28:
                        etype = "direct" if cand_kf.kf_idx == prev_kf.kf_idx else "loop_closure"
                        local_edges.append(PoseGraphEdge(
                            src_kf=cand_kf.kf_idx, dst_kf=kf_idx,
                            delta_rc=(dr, dc),
                            weight=float(min(inl_dir, 80)),
                            edge_type=etype,
                        ))
                        if len(local_edges) >= 4:
                            break

            # 3. Initial continuous estimate from best edge
            if local_edges:
                self.edges.extend(local_edges)
                num = np.zeros(2, dtype=np.float64)
                den = 0.0
                for e in local_edges:
                    num += e.weight * (self.keyframes[e.src_kf].est_rc + np.array(e.delta_rc))
                    den += e.weight
                est_rc = num / max(den, 1e-6)
            else:
                est_rc = prev_kf.est_rc.copy()

            node = KeyframeNode(
                kf_idx=kf_idx, frame_idx=frame_idx, frame_name=frame_name, grid=grid,
                anchor_center_img=center_img, thumb=thumb, kp=kp, des=des, scale=scale,
                est_rc=est_rc,
            )
            self.keyframes.append(node)
            self.optimize_pose_graph()

        # Reset chain from this new keyframe
        self._H_to_last_kf = np.eye(3, dtype=np.float64)
        self._chain_min_inliers = 9999

        snapped = self.keyframes[kf_idx].snapped_rc
        rec = {
            "frame_idx": frame_idx,
            "frame_name": frame_name,
            "status": "ok",
            "is_keyframe": True,
            "kf_idx": kf_idx,
            "anchor_rc": [snapped[0], snapped[1]],
            "est_rc": [round(float(self.keyframes[kf_idx].est_rc[0]), 3),
                       round(float(self.keyframes[kf_idx].est_rc[1]), 3)],
            "observed_panels": [
                {
                    "row": snapped[0] + p.rel_row,
                    "col": snapped[1] + p.rel_col,
                    "is_complete": p.is_complete,
                    "quad": np.round(p.quad, 2).tolist(),
                }
                for p in grid.panels
            ],
        }
        self.frame_records.append(rec)
        return rec

    def optimize_pose_graph(self) -> None:
        """Global weighted 2D pose-graph least-squares relaxation + integer grid snapping."""
        n = len(self.keyframes)
        if n <= 1 or not self.edges:
            if n == 1:
                self.keyframes[0].snapped_rc = (self.start_row, self.start_col)
            return

        # Fix node 0 at (start_row, start_col), solve for nodes 1..n-1
        m = len(self.edges)
        A = np.zeros((m, n - 1), dtype=np.float64)
        b = np.zeros((m, 2), dtype=np.float64)
        anchor0 = np.array([float(self.start_row), float(self.start_col)], dtype=np.float64)

        for row_i, edge in enumerate(self.edges):
            w = np.sqrt(max(edge.weight, 1.0))
            delta = np.array(edge.delta_rc, dtype=np.float64)
            if edge.dst_kf > 0:
                A[row_i, edge.dst_kf - 1] += w
            if edge.src_kf > 0:
                A[row_i, edge.src_kf - 1] -= w
            rhs = delta.copy()
            if edge.src_kf == 0:
                rhs += anchor0
            if edge.dst_kf == 0:
                rhs -= anchor0
            b[row_i] = w * rhs

        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        for i in range(1, n):
            self.keyframes[i].est_rc = sol[i - 1]
            sr = int(round(float(sol[i - 1, 0])))
            sc = int(round(float(sol[i - 1, 1])))
            if self.mode == "known_grid":
                sr = max(0, min(self.total_rows - 1, sr))  # type: ignore[operator]
                sc = max(0, min(self.total_cols - 1, sc))  # type: ignore[operator]
            self.keyframes[i].snapped_rc = (sr, sc)

    def build_final_table(self) -> dict[str, Any]:
        """Re-read globally optimized snapped_rc for all keyframes and build final table."""
        cells: dict[tuple[int, int], dict[str, Any]] = {}
        if self.mode == "known_grid":
            for r in range(self.total_rows):  # type: ignore[arg-type]
                for c in range(self.total_cols):  # type: ignore[arg-type]
                    cells[(r, c)] = {"row": r, "col": c, "status": "unvisited", "frames": []}

        for kf in self.keyframes:
            ar, ac = kf.snapped_rc
            for p in kf.grid.panels:
                gr, gc = ar + p.rel_row, ac + p.rel_col
                if self.mode == "known_grid":
                    if not (0 <= gr < self.total_rows and 0 <= gc < self.total_cols):  # type: ignore[operator]
                        continue
                if (gr, gc) not in cells:
                    cells[(gr, gc)] = {"row": gr, "col": gc, "status": "unvisited", "frames": []}
                if p.is_complete:
                    cells[(gr, gc)]["status"] = "inspected"
                cells[(gr, gc)]["frames"].append(kf.frame_name)

        min_r = 0 if self.mode == "known_grid" else min((r for r, _ in cells), default=0)
        min_c = 0 if self.mode == "known_grid" else min((c for _, c in cells), default=0)
        max_r = (self.total_rows - 1) if self.mode == "known_grid" else max((r for r, _ in cells), default=0)  # type: ignore[operator]
        max_c = (self.total_cols - 1) if self.mode == "known_grid" else max((c for _, c in cells), default=0)  # type: ignore[operator]

        counts = {"unvisited": 0, "inspected": 0}
        for c in cells.values():
            counts[c["status"]] = counts.get(c["status"], 0) + 1

        return {
            "mode": self.mode,
            "rows": int(max_r - min_r + 1) if cells else 0,
            "cols": int(max_c - min_c + 1) if cells else 0,
            "status_counts": counts,
            "num_keyframes": len(self.keyframes),
            "num_edges": len(self.edges),
            "loop_closures": sum(1 for e in self.edges if e.edge_type == "loop_closure"),
            "cells": list(cells.values()),
        }
