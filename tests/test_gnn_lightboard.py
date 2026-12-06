import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gnn_lightboard.intrinsic_albedo import decompose_intrinsic_albedo
from gnn_lightboard.topo_slam import TopologicalSLAM


class TestGnnLightBoardCore(unittest.TestCase):
    def test_intrinsic_albedo_separates_glare(self):
        rng = np.random.default_rng(11)
        base = rng.integers(55, 85, size=(120, 160, 3), dtype=np.uint8)
        v0 = base.copy()
        v1 = base.copy()
        v2 = base.copy()
        # Add strong transient glare to v0 only
        v0[30:70, 50:100] = np.clip(v0[30:70, 50:100].astype(np.int16) + 150, 0, 255).astype(np.uint8)
        res = decompose_intrinsic_albedo([v0, v1, v2])
        albedo = res["albedo"]
        # Albedo inside glare region should stay close to base, not v0
        diff_albedo = float(np.abs(albedo[30:70, 50:100].astype(np.float32) - base[30:70, 50:100].astype(np.float32)).mean())
        self.assertLess(diff_albedo, 5.0)
        self.assertGreater(res["glare_energy_per_view"][0], res["glare_energy_per_view"][1] + 5.0)

    def test_pose_graph_relaxation_corrects_edge_noise(self):
        from gnn_lightboard.topo_slam import KeyframeNode, PoseGraphEdge
        import panel_grid as pg

        slam = TopologicalSLAM(mode="open_traversal", start_row=0, start_col=0)
        dummy_grid = pg.FrameGridResult((100, 100), None, None, [], {})
        for i in range(4):
            slam.keyframes.append(KeyframeNode(
                kf_idx=i, frame_idx=i, frame_name=f"f{i}", grid=dummy_grid,
                anchor_center_img=np.zeros(2), thumb=np.zeros((64, 64), np.float32),
                kp=None, des=None, scale=1.0, est_rc=np.zeros(2),
            ))
        # Noisy sequential edges + exact loop closure 0->3 at (1, 1)
        slam.edges = [
            PoseGraphEdge(0, 1, (0.0, 0.85), weight=20.0, edge_type="chained"),
            PoseGraphEdge(1, 2, (1.15, 0.0), weight=20.0, edge_type="chained"),
            PoseGraphEdge(2, 3, (0.0, -0.1), weight=20.0, edge_type="chained"),
            PoseGraphEdge(0, 3, (1.0, 1.0), weight=80.0, edge_type="loop_closure"),
        ]
        slam.optimize_pose_graph()
        self.assertEqual(slam.keyframes[3].snapped_rc, (1, 1))


if __name__ == "__main__":
    unittest.main()
