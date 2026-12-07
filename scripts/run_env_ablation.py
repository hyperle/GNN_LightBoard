#!/usr/bin/env python3
"""Run 5-Dimension Environmental Perturbation & Anytime Rank-Consistency Ablation.

Compares:
  1. Baseline: HierarchicalLatticeGNN (from gnn_lightboard.hierarchical_gnn)
  2. Ours (b=1.00): DegradableGatedLatticeModel (Symmetry-Breaking Gated Conv + NTS)
  3. Ours (b=0.50, 0.25): Anytime compute-degraded inference + OrderPreservingAdapter
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cross_image_features import FrozenDino
from prepare_dinov2_assets import WEIGHTS_NAME
from surface_core import pack_cells, recover_lattice, unpack_cells

from gnn_lightboard.env_benchmark import (
    ENV_MODES,
    apply_environmental_perturbation,
    compute_rank_consistency,
    evaluate_anomaly_metrics,
    inject_structural_defect,
)
from gnn_lightboard.gated_symmetry import (
    VALID_BUDGETS,
    score_degradable_gated_model,
    train_degradable_gated_model,
)
from gnn_lightboard.hierarchical_gnn import score_hierarchical_gnn, train_hierarchical_gnn
from gnn_lightboard.pipeline import describe_cells_batched, extract_or_load_panel_features


def _score_map_to_pixels(cell_scores: np.ndarray, image: np.ndarray, lattice: dict[str, Any]) -> np.ndarray:
    pack = pack_cells(image, lattice, width=192, height=72)
    up = np.stack([cv2.resize(s, (192, 72), interpolation=cv2.INTER_LINEAR) for s in cell_scores], axis=0)
    px, _ = unpack_cells(up, pack)
    return px


def main() -> None:
    parser = argparse.ArgumentParser(description="5D Environmental Perturbation & Component Ablation")
    parser.add_argument("--limit", type=int, default=50, help="Max panels to load/extract (e.g. 50 or 204)")
    args = parser.parse_args()

    t_start = time.time()
    panels_dir = Path("outputs/panels_3x2/panels")
    cache_dir = Path("outputs/dinov2_all_204")
    out_dir = Path("outputs/env_ablation")
    out_dir.mkdir(parents=True, exist_ok=True)

    assets_dir = Path("dinov2_assets")
    extractor = FrozenDino(assets_dir / "dinov2", assets_dir / WEIGHTS_NAME, threads=12)

    # Load panels (unlabeled training set; hold out test panels separately for eval)
    entries = extract_or_load_panel_features(panels_dir, cache_dir, extractor, limit=args.limit)
    test_stems = {"IMG_4931_8d6561ef_panel_01", "IMG_4932_9b678bd8_panel_01", "IMG_4934_0405ceb8_panel_01"}
    train_descs = [e["descriptors"].astype(np.float32) for e in entries if e["stem"] not in test_stems]
    test_entries = [e for e in entries if e["stem"] in test_stems]

    print(f"Training on {len(train_descs)} unlabeled panels; testing on {len(test_entries)} held-out panels.")

    # 1. Train Baseline HierarchicalLatticeGNN
    base_model, base_stats = train_hierarchical_gnn(train_descs, epochs_lvl1=25, epochs_lvl2=25, seed=42)

    # 2. Train Ours: DegradableGatedLatticeModel + OrderPreservingAdapters
    ours_model, adapters, ours_stats = train_degradable_gated_model(
        train_descs, epochs_lvl1=25, epochs_lvl2=25, seed=42
    )

    # 3. Evaluate on 5-Dimension Environmental Benchmark (with descriptor caching)
    desc_cache_dir = out_dir / "desc_cache"
    desc_cache_dir.mkdir(parents=True, exist_ok=True)
    env_results: dict[str, Any] = {}
    rank_scores_by_budget: dict[float, list[np.ndarray]] = {b: [] for b in VALID_BUDGETS}

    for mode_idx, mode in enumerate(ENV_MODES):
        base_maps, nts_maps, gt_masks = [], [], []
        ours_maps_by_b: dict[float, list[np.ndarray]] = {b: [] for b in VALID_BUDGETS}

        for p_idx, entry in enumerate(test_entries):
            img = cv2.imread(str(entry["path"]))
            if img is None:
                continue
            lat = recover_lattice(img)
            if not lat.get("reliable"):
                continue

            # Inject physical defect on clean panel, then apply environmental perturbation
            defect_type = "crack" if p_idx % 2 == 0 else "burn_spot"
            defective_img, gt_mask = inject_structural_defect(
                img, defect_type=defect_type, seed=100 + mode_idx * 10 + p_idx
            )
            perturbed_img = apply_environmental_perturbation(
                defective_img, mode=mode, severity=1.0, seed=200 + mode_idx * 10 + p_idx
            )

            cache_npz = desc_cache_dir / f"{entry['stem']}_{mode}.npz"
            if cache_npz.exists():
                desc = np.load(cache_npz, allow_pickle=False)["descriptors"].astype(np.float32)
            else:
                pack = pack_cells(perturbed_img, lat, width=192, height=72)
                if len(pack["cells"]) < 4:
                    continue
                desc = describe_cells_batched(extractor, pack["cells"])
                np.savez_compressed(cache_npz, descriptors=desc.astype(np.float16))

            # Baseline score
            sc_base = score_hierarchical_gnn(base_model, desc)["fused_score"]
            base_maps.append(_score_map_to_pixels(sc_base, perturbed_img, lat))
            gt_masks.append(gt_mask)

            # Component ablation: +NTS only (use_gate=False)
            sc_nts = score_degradable_gated_model(ours_model, desc, budget=1.00, use_gate=False)["fused_score"]
            nts_maps.append(_score_map_to_pixels(sc_nts, perturbed_img, lat))

            # Ours (+NTS +SymGate) across budgets b in {0.25, 0.50, 1.00}
            for bud in VALID_BUDGETS:
                ad = adapters.get(bud)
                sc_ours = score_degradable_gated_model(ours_model, desc, budget=bud, adapter=ad, use_gate=True)["fused_score"]
                px_ours = _score_map_to_pixels(sc_ours, perturbed_img, lat)
                ours_maps_by_b[bud].append(px_ours)
                rank_scores_by_budget[bud].append(sc_ours.ravel())

        env_results[mode] = {
            "baseline_gnn": evaluate_anomaly_metrics(base_maps, gt_masks),
            "ours_nts_only": evaluate_anomaly_metrics(nts_maps, gt_masks),
            "ours_b1.00": evaluate_anomaly_metrics(ours_maps_by_b[1.00], gt_masks),
            "ours_b0.50": evaluate_anomaly_metrics(ours_maps_by_b[0.50], gt_masks),
            "ours_b0.25": evaluate_anomaly_metrics(ours_maps_by_b[0.25], gt_masks),
        }

    # 4. Evaluate Known Real White-Mark ROI (IMG_4936_0f51586f_panel_01)
    km_entry = next((e for e in entries if e["stem"] == "IMG_4936_0f51586f_panel_01"), None)
    km_eval: dict[str, Any] = {}
    if km_entry is not None:
        km_img = cv2.imread(str(km_entry["path"]))
        km_lat = recover_lattice(km_img)
        x, y, w, h = 141, 167, 42, 77
        roi_mask = np.zeros(km_img.shape[:2], dtype=np.uint8)
        roi_mask[y : y + h, x : x + w] = 1
        km_desc = km_entry["descriptors"].astype(np.float32)

        sc_base_km = score_hierarchical_gnn(base_model, km_desc)["fused_score"]
        px_base_km = _score_map_to_pixels(sc_base_km, km_img, km_lat)
        km_eval["baseline_gnn"] = evaluate_anomaly_metrics([px_base_km], [roi_mask])

        for bud in VALID_BUDGETS:
            sc_o = score_degradable_gated_model(ours_model, km_desc, budget=bud, adapter=adapters.get(bud))["fused_score"]
            px_o = _score_map_to_pixels(sc_o, km_img, km_lat)
            km_eval[f"ours_b{bud:.2f}"] = evaluate_anomaly_metrics([px_o], [roi_mask])

    # 5. Rank Consistency across compute budgets
    full_vec = np.concatenate(rank_scores_by_budget[1.00])
    rank_consistency = {
        "b0.50_vs_b1.00": compute_rank_consistency(np.concatenate(rank_scores_by_budget[0.50]), full_vec),
        "b0.25_vs_b1.00": compute_rank_consistency(np.concatenate(rank_scores_by_budget[0.25]), full_vec),
    }

    report = {
        "train_stats": {"baseline": base_stats, "ours": ours_stats},
        "env_benchmark_5d": env_results,
        "known_real_white_mark": km_eval,
        "anytime_rank_consistency": rank_consistency,
        "total_seconds": round(time.time() - t_start, 2),
    }
    (out_dir / "ablation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
