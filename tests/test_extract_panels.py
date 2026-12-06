"""Behavior checks for geometric extraction and traceable full-resolution crops."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

spec = importlib.util.spec_from_file_location("extract_panels", Path(__file__).parents[1] / "scripts" / "extract_panels.py")
extract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract)


def synthetic_panel(clipped=False, internal_gap=4):
    image = np.full((1200, 900, 3), 65, np.uint8)
    top = -100 if clipped else 100
    cv2.rectangle(image, (180, top), (720, 1110), (245, 245, 245), -1)
    cv2.rectangle(image, (200, top + 20), (700, 1090), (145, 105, 65), -1)
    for x in range(283, 700, 83):
        cv2.line(image, (x, max(0, top + 20)), (x, 1090), (220, 220, 220), 2)
    for y in range(max(0, top + 100), 1090, 82):
        cv2.line(image, (200, y), (700, y), (220, 220, 220), 2)
    if internal_gap:
        cv2.rectangle(image, (200, 490), (700, 490 + internal_gap - 1), (248, 248, 248), -1)
    return image


class GeometryBehaviorTests(unittest.TestCase):
    def test_complete_module_stays_whole_across_cell_grid(self):
        candidates, _ = extract.geometry_candidates(synthetic_panel(), .015)
        self.assertEqual(len(candidates), 1)
        q = extract.order_quad(candidates[0]["quad"])
        expected = np.float32([[200, 120], [700, 120], [700, 1090], [200, 1090]])
        self.assertLess(float(np.max(np.linalg.norm(q - expected, axis=1))), 7)

    def test_clipped_module_is_not_exported(self):
        candidates, rejected = extract.geometry_candidates(synthetic_panel(clipped=True), .015)
        self.assertEqual(candidates, [])
        self.assertGreater(rejected["touches_image_boundary"], 0)

    def test_internal_wide_flat_gap_is_not_a_frame(self):
        image = synthetic_panel(clipped=True, internal_gap=8)
        candidates, rejected = extract.geometry_candidates(image, .015)
        self.assertEqual(candidates, [])
        self.assertGreater(rejected["weak_end_frame_possible_internal_cell_gap"], 0)

    def test_homography_maps_source_corners_to_destination(self):
        image = np.zeros((1000, 900, 3), np.uint8)
        quad = np.float32([[220, 100], [590, 130], [780, 920], [80, 900]])
        crop, source_order, matrix = extract.rectify(image, quad, .5, 800)
        transformed = cv2.perspectiveTransform(source_order[None], matrix)[0]
        expected = np.float32([[0, 0], [399, 0], [399, 799], [0, 799]])
        np.testing.assert_allclose(transformed, expected, atol=.001)
        self.assertEqual(crop.shape[:2], (800, 400))

    def test_foreshortening_does_not_rotate_a_module(self):
        image = np.zeros((600, 900, 3), np.uint8)
        quad = np.float32([[200, 100], [600, 100], [700, 400], [100, 400]])
        _, ordered, _ = extract.rectify(image, quad, .5, 800)
        np.testing.assert_allclose(ordered, quad, atol=.001)

    def test_auto_camera_ratio_recovers_a_foreshortened_rectangle(self):
        width, height, focal = 1280, 960, 900.0
        intrinsic = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        physical_width, physical_height = 1.2, 2.3
        object_points = np.float64([[0, 0, 0], [physical_width, 0, 0],
                                  [physical_width, physical_height, 0], [0, physical_height, 0]])
        projected, _ = cv2.projectPoints(object_points, np.array([1.0, .1, .02]),
                                        np.array([-.6, -1.0, 5.0]), intrinsic, None)
        quad = projected.reshape(4, 2).astype(np.float32)
        camera = {"available": True, "focal_pixels_estimate": focal}
        ratio, info = extract.estimate_aspect_ratio((height, width), quad, camera)
        self.assertAlmostEqual(ratio, physical_width / physical_height, places=5)
        self.assertEqual(info["method"], "exif_camera_rectangle_estimate")
        image = np.zeros((height, width, 3), np.uint8)
        crop, source, matrix = extract.rectify(image, quad, None, 1200, "landscape", camera)
        self.assertEqual(crop.shape[1], 1200)
        self.assertAlmostEqual(crop.shape[1] / crop.shape[0], physical_height / physical_width, delta=.003)
        destination = cv2.perspectiveTransform(source[None], matrix)[0]
        np.testing.assert_allclose(destination, [[0, 0], [1199, 0], [1199, crop.shape[0] - 1], [0, crop.shape[0] - 1]], atol=.001)

    def test_auto_without_camera_uses_a_documented_edge_approximation(self):
        quad = np.float32([[200, 100], [400, 100], [400, 700], [200, 700]])
        ratio, info = extract.estimate_aspect_ratio((800, 900), quad)
        self.assertAlmostEqual(ratio, 1 / 3)
        self.assertEqual(info["method"], "projected_edge_length_approximation")
        crop, _, _ = extract.rectify(np.zeros((800, 900, 3), np.uint8), quad, None, 900, "landscape")
        self.assertEqual(crop.shape[:2], (300, 900))

    def test_frame_mode_includes_the_whole_silver_border(self):
        image = synthetic_panel()
        candidates, _ = extract.geometry_candidates(image, .015)
        frame, info = extract.expand_to_frame(image, candidates[0]["quad"])
        self.assertIsNotNone(frame)
        expected = np.float32([[180, 100], [720, 100], [720, 1110], [180, 1110]])
        self.assertLess(float(np.max(np.linalg.norm(frame - expected, axis=1))), 7)
        self.assertEqual(info["method"], "bright_frame_outer_edge_fit")

    def test_confirmed_white_band_roi_is_recovered_below_a_clipped_neighbor(self):
        image = np.full((800, 900, 3), 50, np.uint8)
        cv2.rectangle(image, (190, -20), (710, 710), (240, 240, 240), -1)
        cv2.rectangle(image, (200, -20), (700, 700), (145, 105, 65), -1)
        # This is the user-confirmed ROI boundary, even without four metal sides.
        cv2.rectangle(image, (200, 240), (700, 248), (248, 248, 248), -1)
        for x in range(280, 700, 80):
            cv2.line(image, (x, 250), (x, 700), (220, 220, 220), 2)
        candidates, _ = extract.separator_region_candidates(image, .015)
        self.assertEqual(len(candidates), 1)
        quad = candidates[0]["quad"]
        self.assertGreater(quad[:, 1].min(), 240)
        self.assertLess(quad[:, 1].min(), 255)
        self.assertGreater(quad[:, 1].max(), 690)
        self.assertEqual(candidates[0]["target_definition"], "user_confirmed_white_band_region")
        crop, _, _ = extract.rectify(image, quad, None, 1000, "landscape")
        self.assertLess(crop.shape[1] / crop.shape[0], 1.25)
        self.assertGreater(crop.shape[1] / crop.shape[0], 1.03)

    def test_separator_mode_does_not_fabricate_a_region_for_a_clipped_uniform_plane(self):
        image = np.full((800, 900, 3), (145, 105, 65), np.uint8)
        candidates, rejected = extract.separator_region_candidates(image, .015)
        self.assertEqual(candidates, [])
        self.assertEqual(rejected["no_bounded_separator_region"], 1)

    def test_batch_writes_provenance_and_resume_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs, outputs = root / "input", root / "output"
            inputs.mkdir()
            source = inputs / "module.png"
            cv2.imwrite(str(source), synthetic_panel())
            original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
            args = extract.parse_args(["--input", str(inputs), "--output", str(outputs),
                                       "--aspect-ratio", ".5", "--output-long-edge", "800",
                                       "--orientation", "source", "--boundary", "glass", "--target", "module"])
            with contextlib.redirect_stdout(io.StringIO()):
                summary = extract.run(args)
            self.assertEqual(summary["panel_count"], 1)
            self.assertFalse(summary["neural_inference_performed"])
            self.assertTrue(summary["aspect_ratio_assumed"])
            record = json.loads(next((outputs / "metadata").glob("*.json")).read_text())
            self.assertEqual(record["source_sha256"], original_hash)
            crop = cv2.imread(str(outputs / record["panels"][0]["file"]))
            self.assertEqual(crop.shape[:2], (800, 400))
            self.assertTrue((outputs / "review.html").is_file())
            args.resume = True
            with patch.object(extract, "read_image", side_effect=AssertionError("resume re-decoded source")):
                with contextlib.redirect_stdout(io.StringIO()):
                    resumed = extract.run(args)
            self.assertEqual(resumed["panel_count"], 1)
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), original_hash)
            args.aspect_ratio = .6
            with self.assertRaisesRegex(RuntimeError, "settings differ"):
                extract.run(args)


if __name__ == "__main__":
    unittest.main()
