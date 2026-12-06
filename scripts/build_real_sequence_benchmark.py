#!/usr/bin/env python3
"""Path A: Real-texture stitched PV array & continuous overlapping UAV sequence.

Stitches real rectified PV panels from outputs/panels_3x2/panels/ into a 3x4
solar array canvas, simulates a continuous overlapping snake UAV flight with
mild perspective tilt and a transient glare event, and evaluates both
open_traversal and known_grid topological mapping accuracy against ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import local_topo_map as ltm


def _select_real_panels(panels_dir: Path, count: int = 12, known_mark_name: str = "IMG_4936_0f51586f_panel_01.jpg") -> list[Path]:
    all_jpgs = sorted(panels_dir.glob("*.jpg"))
    if len(all_jpgs) < count:
        raise SystemExit(f"Need at least {count} panels in {panels_dir}, found {len(all_jpgs)}")
    step = max(1, len(all_jpgs) // count)
    chosen = [all_jpgs[i * step] for i in range(count)]
    known_path = panels_dir / known_mark_name
    if known_path.exists() and known_path not in chosen:
        chosen[5] = known_path  # place at (1, 1) in 3x4 grid
    return chosen


def build_real_array_canvas(
    panel_paths: list[Path],
    rows: int = 3,
    cols: int = 4,
    panel_w: int = 360,
    panel_h: int = 240,
    gap: int = 18,
    margin: int = 160,
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[int, int, int, int]]]:
    """Stitch real PV panel images into an M x N solar array canvas."""
    h = margin * 2 + rows * panel_h + (rows - 1) * gap
    w = margin * 2 + cols * panel_w + (cols - 1) * gap
    canvas = np.full((h, w, 3), 132, dtype=np.uint8)  # concrete/ground background

    # Subtle concrete texture so SIFT/ORB doesn't fail on flat borders
    rng = np.random.default_rng(123)
    noise = rng.integers(-8, 9, size=(h, w, 1), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    rects: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    idx = 0
    for r in range(rows):
        for c in range(cols):
            img = cv2.imread(str(panel_paths[idx]))
            idx += 1
            resized = cv2.resize(img, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
            x0 = margin + c * (panel_w + gap)
            y0 = margin + r * (panel_h + gap)
            x1 = x0 + panel_w
            y1 = y0 + panel_h
            # White separator band / aluminum frame
            cv2.rectangle(canvas, (x0 - 6, y0 - 6), (x1 + 6, y1 + 6), (232, 232, 232), -1)
            canvas[y0:y1, x0:x1] = resized
            rects[(r, c)] = (x0, y0, x1, y1)
    return canvas, rects


def _render_uav_frame(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    fov_w: float,
    fov_h: float,
    out_w: int = 960,
    out_h: int = 720,
    tilt_deg: float = 0.0,
    add_glare: bool = False,
) -> np.ndarray:
    """Sample a perspective UAV camera frame centered at (cx, cy) on the canvas."""
    hw, hh = fov_w * 0.5, fov_h * 0.5
    # Mild perspective trapezoid when tilted
    skew = hh * np.tan(np.deg2rad(tilt_deg)) * 0.35
    src = np.array([
        [cx - hw + skew, cy - hh],
        [cx + hw - skew, cy - hh],
        [cx + hw + skew, cy + hh],
        [cx - hw - skew, cy + hh],
    ], dtype=np.float32)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    frame = cv2.warpPerspective(canvas, M, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if add_glare:
        yy, xx = np.mgrid[0:out_h, 0:out_w]
        gx, gy = int(out_w * 0.55), int(out_h * 0.45)
        blob = np.exp(-(((xx - gx) / 85.0) ** 2 + ((yy - gy) / 65.0) ** 2))
        glare = (blob[..., None] * 145.0).astype(np.float32)
        frame = np.clip(frame.astype(np.float32) + glare, 0, 255).astype(np.uint8)
    return frame


def generate_and_evaluate(
    panels_dir: Path,
    output_dir: Path,
    rows: int = 3,
    cols: int = 4,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    panel_paths = _select_real_panels(panels_dir, count=rows * cols)
    canvas, rects = build_real_array_canvas(panel_paths, rows=rows, cols=cols)
    cv2.imwrite(str(output_dir / "stitched_array_gt.jpg"), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    # Snake waypoints with intermediate 50% step frames (~65-70% overlap between adjacent frames)
    snake_rc = []
    for r in range(rows):
        col_order = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        for c in col_order:
            snake_rc.append((r, c))

    waypoints = []
    for i, (r, c) in enumerate(snake_rc):
        x0, y0, x1, y1 = rects[(r, c)]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        waypoints.append((cx, cy, r, c, True))
        if i + 1 < len(snake_rc):
            nr, nc = snake_rc[i + 1]
            nx0, ny0, nx1, ny1 = rects[(nr, nc)]
            ncx, ncy = 0.5 * (nx0 + nx1), 0.5 * (ny0 + ny1)
            # Midpoint frame with ~65% overlap to both neighbors
            mid_r = r if abs(nc - c) <= abs(nr - r) else r
            waypoints.append((0.5 * (cx + ncx), 0.5 * (cy + ncy), r, c, False))

    panel_w = rects[(0, 0)][2] - rects[(0, 0)][0]
    panel_h = rects[(0, 0)][3] - rects[(0, 0)][1]
    fov_w, fov_h = panel_w * 2.05, panel_h * 2.05

    mapper_open = ltm.LocalTopologicalMapper(mode="open_traversal", start_row=0, start_col=0)
    mapper_known = ltm.LocalTopologicalMapper(mode="known_grid", total_rows=rows, total_cols=cols, start_row=0, start_col=0)

    gt_records = []
    open_correct = 0
    known_correct = 0
    evaluated_center_frames = 0

    open_ov_dir = output_dir / "overlays_open"
    known_ov_dir = output_dir / "overlays_known"
    open_ov_dir.mkdir(parents=True, exist_ok=True)
    known_ov_dir.mkdir(parents=True, exist_ok=True)

    for idx, (cx, cy, gt_r, gt_c, is_center) in enumerate(waypoints):
        tilt = 2.0 * np.sin(idx * 0.5)
        add_glare = (gt_r == 0 and gt_c == 2 and is_center)
        frame = _render_uav_frame(canvas, cx, cy, fov_w, fov_h, tilt_deg=tilt, add_glare=add_glare)
        fname = f"seq_{idx:03d}.jpg"
        cv2.imwrite(str(frames_dir / fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        log_open = mapper_open.process_frame(fname, frame)
        log_known = mapper_known.process_frame(fname, frame)

        if is_center:
            evaluated_center_frames += 1
            if log_open.get("anchor_rc") == [gt_r, gt_c]:
                open_correct += 1
            if log_known.get("anchor_rc") == [gt_r, gt_c]:
                known_correct += 1

        cv2.imwrite(str(open_ov_dir / f"seq_{idx:03d}_topo.jpg"), ltm.render_map_overlay(frame, log_open, mapper_open))
        cv2.imwrite(str(known_ov_dir / f"seq_{idx:03d}_topo.jpg"), ltm.render_map_overlay(frame, log_known, mapper_known))

        gt_records.append({
            "frame_idx": idx,
            "frame_name": fname,
            "is_panel_center": is_center,
            "gt_rc": [gt_r, gt_c],
            "open_pred_rc": log_open.get("anchor_rc"),
            "known_pred_rc": log_known.get("anchor_rc"),
            "has_synthetic_glare": add_glare,
        })

    table_open = mapper_open.normalized_table()
    table_known = mapper_known.normalized_table()
    metrics = {
        "rows": rows,
        "cols": cols,
        "total_frames": len(waypoints),
        "center_frames_evaluated": evaluated_center_frames,
        "open_traversal_accuracy": round(open_correct / max(1, evaluated_center_frames), 4),
        "known_grid_accuracy": round(known_correct / max(1, evaluated_center_frames), 4),
        "open_recovered_shape": [table_open["rows"], table_open["cols"]],
        "open_status_counts": table_open["status_counts"],
        "known_status_counts": table_known["status_counts"],
        "records": gt_records,
    }
    (output_dir / "benchmark_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    ltm.save_map_artifacts(output_dir / "map_open", mapper_open)
    ltm.save_map_artifacts(output_dir / "map_known", mapper_known)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Build and evaluate Path A real-texture continuous sequence.")
    parser.add_argument("--panels", type=Path, default=Path("outputs/panels_3x2/panels"))
    parser.add_argument("--output", type=Path, default=Path("outputs/real_seq_benchmark"))
    parser.add_argument("--rows", type=int, default=3)
    parser.add_argument("--cols", type=int, default=4)
    args = parser.parse_args()
    metrics = generate_and_evaluate(args.panels, args.output, rows=args.rows, cols=args.cols)
    print(json.dumps({k: v for k, v in metrics.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
