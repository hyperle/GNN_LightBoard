#!/usr/bin/env python3
"""Run dual-mode local topological mapping on a UAV PV inspection sequence."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2

import extract_panels as ep
import local_topo_map as ltm


IMAGE_EXTS = {".heic", ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Pure-vision PV panel row/col localization and local topological mapping."
    )
    parser.add_argument("--input", type=Path, required=True, help="Ordered image sequence directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory (must be empty or new).")
    parser.add_argument("--mode", choices=ltm.VALID_MODES, default="open_traversal")
    parser.add_argument("--rows", type=int, default=None, help="Total rows (required for known_grid).")
    parser.add_argument("--cols", type=int, default=None, help="Total cols (required for known_grid).")
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--start-col", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of frames to process.")
    parser.add_argument("--defect-summary", type=Path, default=None,
                        help="Optional per-frame defect summary JSON (keyed by filename stem).")
    return parser.parse_args(argv)


def run(args) -> dict:
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    overlays_dir = args.output / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if args.limit is not None:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"No images found in {args.input}")

    defect_by_stem = {}
    if args.defect_summary and args.defect_summary.exists():
        defect_by_stem = json.loads(args.defect_summary.read_text(encoding="utf-8"))

    mapper = ltm.LocalTopologicalMapper(
        mode=args.mode,
        total_rows=args.rows,
        total_cols=args.cols,
        start_row=args.start_row,
        start_col=args.start_col,
    )

    manifest_rows = []
    for path in files:
        image = ep.read_image(path)
        d_info = defect_by_stem.get(path.stem)
        log = mapper.process_frame(path.name, image, defect_info=d_info)

        vis = ltm.render_map_overlay(image, log, mapper)
        cv2.imwrite(str(overlays_dir / f"{path.stem}_topo.jpg"), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        nxt = log.get("next_target") or {}
        anchor_rc = log.get("anchor_rc") or ["", ""]
        manifest_rows.append({
            "frame_idx": log["frame_idx"],
            "frame_name": path.name,
            "status": log["status"],
            "anchor_row": anchor_rc[0],
            "anchor_col": anchor_rc[1],
            "physical_id": log.get("anchor_physical_id", ""),
            "next_target_id": nxt.get("target_physical_id", ""),
            "next_direction": nxt.get("direction", ""),
        })

    with (args.output / "physical_id_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_idx", "frame_name", "status",
                "anchor_row", "anchor_col", "physical_id",
                "next_target_id", "next_direction",
            ],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    return ltm.save_map_artifacts(args.output, mapper)


def main(argv=None):
    args = parse_args(argv)
    summary = run(args)
    table = summary["table"]
    print(
        f"Done ({summary['mode']}): {summary['total_frames']} frames -> "
        f"grid {table['rows']}x{table['cols']}, counts={table['status_counts']}"
    )


if __name__ == "__main__":
    main()
