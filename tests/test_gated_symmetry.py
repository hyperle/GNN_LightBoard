#!/usr/bin/env python3
"""Unit tests for 5D environmental benchmark and DegradableGatedLatticeModel."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gnn_lightboard.env_benchmark import (  # noqa: E402
    ENV_MODES,
    apply_environmental_perturbation,
    compute_auroc,
    compute_fpr_at_tpr,
    compute_pro,
    compute_rank_consistency,
    inject_structural_defect,
)
from gnn_lightboard.gated_symmetry import (  # noqa: E402
    DegradableGatedLatticeModel,
    NormalTailSuppressionLoss,
    OrderPreservingAdapter,
    SymmetryBreakingGatedBlock,
    VALID_BUDGETS,
    score_degradable_gated_model,
    train_degradable_gated_model,
)


class TestEnvBenchmark(unittest.TestCase):
    def test_all_env_modes_and_defect_injection(self):
        img = np.full((120, 180, 3), 120, dtype=np.uint8)
        for mode in ENV_MODES:
            out = apply_environmental_perturbation(img, mode=mode, severity=1.0, seed=7)
            self.assertEqual(out.shape, img.shape)
            self.assertEqual(out.dtype, np.uint8)
        for dtype in ("crack", "burn_spot"):
            def_img, mask = inject_structural_defect(img, defect_type=dtype, seed=3)
            self.assertEqual(def_img.shape, img.shape)
            self.assertEqual(mask.shape, (120, 180))
            self.assertGreater(int(mask.sum()), 0)

    def test_metrics_perfect_separation(self):
        gt = np.zeros((32, 32), dtype=np.uint8)
        gt[10:18, 10:18] = 1
        scores = np.random.default_rng(0).uniform(0.0, 0.2, size=(32, 32))
        scores[10:18, 10:18] = 0.9
        self.assertAlmostEqual(compute_auroc(scores, gt), 1.0, places=4)
        self.assertAlmostEqual(compute_auroc(scores, gt, max_fpr=0.05), 1.0, places=4)
        self.assertAlmostEqual(compute_fpr_at_tpr(scores, gt, 0.95), 0.0, places=4)
        self.assertGreater(compute_pro([scores], [gt], max_fpr=0.30), 0.95)

    def test_rank_consistency(self):
        a = np.array([0.1, 0.4, 0.2, 0.8, 0.5])
        b = np.array([0.2, 0.5, 0.3, 0.9, 0.6])
        res = compute_rank_consistency(a, b)
        self.assertAlmostEqual(res["kendall_tau"], 1.0, places=4)
        self.assertAlmostEqual(res["spearman_rho"], 1.0, places=4)


class TestGatedSymmetry(unittest.TestCase):
    def test_slimmable_gated_block_and_model_budgets(self):
        model = DegradableGatedLatticeModel(in_dim=768, hidden_dim=64, nhead=4)
        x = torch.randn(4, 32, 768)
        mask = torch.zeros(4, 32, dtype=torch.bool)
        for bud in VALID_BUDGETS:
            pred, pooled, gate_map = model.forward_subcell(x, mask, budget=bud)
            self.assertEqual(pred.shape, (4, 32, 768))
            self.assertEqual(gate_map.shape, (4, 4, 8))
            self.assertTrue(torch.all((gate_map >= 0.0) & (gate_map <= 1.0)))
            self.assertEqual(pooled.shape[0], 4)

    def test_normal_tail_suppression_loss(self):
        loss_fn = NormalTailSuppressionLoss(tail_quantile=0.80, tail_weight=0.5)
        pred = torch.randn(4, 32, 768, requires_grad=True)
        target = torch.randn(4, 32, 768)
        loss = loss_fn(pred, target)
        loss.backward()
        self.assertGreater(float(loss.item()), 0.0)
        self.assertIsNotNone(pred.grad)

    def test_train_and_score_end_to_end(self):
        rng = np.random.default_rng(11)
        panels = [rng.normal(size=(12, 4, 8, 768)).astype(np.float32) for _ in range(2)]
        for p in panels:
            p /= np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-6)
        model, adapters, stats = train_degradable_gated_model(panels, epochs_lvl1=2, epochs_lvl2=2, seed=5)
        self.assertEqual(stats["total_unlabeled_panels"], 2)
        for bud in VALID_BUDGETS:
            out = score_degradable_gated_model(model, panels[0], budget=bud, adapter=adapters.get(bud))
            self.assertEqual(out["fused_score"].shape, (12, 4, 8))
            self.assertEqual(out["gate_map"].shape, (12, 4, 8))


if __name__ == "__main__":
    unittest.main()
