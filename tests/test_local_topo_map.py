import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import local_topo_map as ltm
import panel_grid as pg


def _make_synthetic_array_canvas(rows: int = 3, cols: int = 4, panel_w: int = 240, panel_h: int = 200, gap: int = 18):
    """Build a synthetic PV array canvas with unique per-panel visual textures."""
    rng = np.random.default_rng(42)
    h = rows * panel_h + (rows + 1) * gap + 120
    w = cols * panel_w + (cols + 1) * gap + 120
    canvas = np.full((h, w, 3), 135, dtype=np.uint8)  # gray concrete background

    panel_rects = {}
    ox, oy = 60, 60
    for r in range(rows):
        for c in range(cols):
            x0 = ox + gap + c * (panel_w + gap)
            y0 = oy + gap + r * (panel_h + gap)
            x1 = x0 + panel_w
            y1 = y0 + panel_h
            # White frame border
            cv2.rectangle(canvas, (x0 - 4, y0 - 4), (x1 + 4, y1 + 4), (225, 225, 225), -1)
            # Blue PV cells
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (150, 85, 40), -1)
            # Cell grid lines (thin internal lines, thinner than outer white frame)
            for gx in range(x0 + panel_w // 4, x1, panel_w // 4):
                cv2.line(canvas, (gx, y0), (gx, y1), (210, 210, 210), 1)
            for gy in range(y0 + panel_h // 4, y1, panel_h // 4):
                cv2.line(canvas, (x0, gy), (x1, gy), (210, 210, 210), 1)
            # Unique subtle visual landmarks per panel (dust/clip/mark) for feature matching
            for _ in range(12):
                px = int(rng.integers(x0 + 12, x1 - 12))
                py = int(rng.integers(y0 + 12, y1 - 12))
                rad = int(rng.integers(3, 8))
                col_val = (int(rng.integers(140, 220)), int(rng.integers(140, 220)), int(rng.integers(140, 220)))
                cv2.circle(canvas, (px, py), rad, col_val, -1)
            panel_rects[(r, c)] = (x0, y0, x1, y1)
    return canvas, panel_rects


def _crop_uav_view(canvas: np.ndarray, rect: tuple[int, int, int, int], margin: int = 85) -> np.ndarray:
    x0, y0, x1, y1 = rect
    h, w = canvas.shape[:2]
    cx0 = max(0, x0 - margin)
    cy0 = max(0, y0 - margin)
    cx1 = min(w, x1 + margin)
    cy1 = min(h, y1 + margin)
    crop = canvas[cy0:cy1, cx0:cx1].copy()
    return cv2.resize(crop, (800, 650), interpolation=cv2.INTER_LINEAR)


class TestLocalTopoMap(unittest.TestCase):
    def test_single_frame_grid_and_boundary(self):
        canvas, rects = _make_synthetic_array_canvas(rows=2, cols=3)
        # Top-right panel (0, 2): should have no top and no right neighbor
        view = _crop_uav_view(canvas, rects[(0, 2)], margin=90)
        res = pg.extract_frame_grid(view)
        self.assertEqual(res.status, "ok")
        self.assertIsNotNone(res.anchor_index)
        rel_coords = {(p.rel_row, p.rel_col): p.is_complete for p in res.panels}
        self.assertTrue(rel_coords[(0, 0)])
        self.assertIn((0, -1), rel_coords)
        self.assertIn((1, 0), rel_coords)
        self.assertTrue(res.boundary_flags["right"])
        self.assertTrue(res.boundary_flags["top"])

    def test_dual_mode_snake_traversal(self):
        canvas, rects = _make_synthetic_array_canvas(rows=2, cols=3)
        # Continuous snake traversal: (0,0)->(0,1)->(0,2)->(1,2)->(1,1)->(1,0)
        gt_seq = [(0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0)]

        mapper_open = ltm.LocalTopologicalMapper(mode="open_traversal", start_row=0, start_col=0)
        mapper_known = ltm.LocalTopologicalMapper(
            mode="known_grid", total_rows=2, total_cols=3, start_row=0, start_col=0
        )

        for idx, (gr, gc) in enumerate(gt_seq):
            view = _crop_uav_view(canvas, rects[(gr, gc)], margin=90)
            defect_info = {"needs_recheck": (gr == 1 and gc == 1), "supported_count": 1 if (gr == 1 and gc == 1) else 0}
            log_open = mapper_open.process_frame(f"frame_{idx:02d}.jpg", view, defect_info=defect_info)
            log_known = mapper_known.process_frame(f"frame_{idx:02d}.jpg", view, defect_info=defect_info)

            self.assertEqual(log_open["anchor_rc"], [gr, gc])
            self.assertEqual(log_known["anchor_rc"], [gr, gc])

        table_open = mapper_open.normalized_table()
        table_known = mapper_known.normalized_table()
        self.assertEqual(table_open["rows"], 2)
        self.assertEqual(table_open["cols"], 3)
        self.assertEqual(table_open["status_counts"]["inspected"], 5)
        self.assertEqual(table_open["status_counts"]["needs_recheck"], 1)
        self.assertEqual(table_known["status_counts"]["inspected"], 5)
        self.assertEqual(table_known["status_counts"]["needs_recheck"], 1)

        # Next target should recommend the needs_recheck panel (1, 1)
        nxt = mapper_known.recommend_next_target((1, 0))
        self.assertIsNotNone(nxt)
        self.assertEqual((nxt["target_row"], nxt["target_col"]), (1, 1))
        self.assertEqual(nxt["reason"], "needs_recheck")

    def test_physical_id_donor_exclusion(self):
        import defect_neural_v5 as dnv5

        rng = np.random.default_rng(7)
        entries = []
        perturbations = []
        # Create 4 entries across 2 distinct physical_ids, with different profiles so they land in different visual groups
        for idx, pid in enumerate(["R00_C00", "R00_C00", "R00_C01", "R01_C00"]):
            desc = rng.normal(size=(4, 8, 768)).astype(np.float32)
            desc /= np.linalg.norm(desc, axis=-1, keepdims=True)
            prof = rng.normal(size=(32, 16)).astype(np.float32)
            prof /= np.linalg.norm(prof, axis=-1, keepdims=True)
            entries.append({
                "id": f"img_{idx}",
                "descriptors": desc,
                "profile": prof,
                "signature": rng.normal(size=(16,)).astype(np.float32),
                "physical_id": pid,
            })
            perturbations.append([desc.copy(), desc.copy()])

        bank = dnv5.NeuralCrossBank(entries, perturbations)
        # Force distinct visual groups so only physical_id exclusion prevents index 0 & 1 from matching each other
        bank.groups = np.array([0, 1, 2, 3], dtype=np.int32)
        donors_0 = bank.donors(0)
        self.assertNotIn(1, donors_0)
        self.assertEqual(set(donors_0), {2, 3})


if __name__ == "__main__":
    unittest.main()
