#!/usr/bin/env python3
"""Extract complete PV modules without manual labels; never modify source images.

geometry: conservative, photo-specific blue-glass / silver-frame baseline.
sam3: text-prompt instance masks using the optional official SAM 3 package.
All crops are geometric resamplings of the original oriented image.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import ctypes
import ctypes.util
from functools import lru_cache
import math
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

VERSION = "3.0"
EXTENSIONS = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def read_image(path: Path) -> np.ndarray:
    """Return BGR pixels after orientation; HEIC fallback uses installed ImageMagick."""
    if path.suffix.lower() in {".heic", ".heif"}:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except ImportError:
            command = shutil.which("magick") or shutil.which("convert")
            if not command:
                raise RuntimeError("HEIC requires pillow-heif or ImageMagick with HEIC support")
            result = subprocess.run(
                [command, str(path), "-auto-orient", "-depth", "8", "ppm:-"],
                check=True, capture_output=True, timeout=90,
            )
            image = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Could not decode {path}")
            return image
    with Image.open(path) as source:
        image = np.array(ImageOps.exif_transpose(source).convert("RGB"))
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def resize_image(image: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, long_edge / max(h, w))
    return cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def order_quad(points: np.ndarray) -> np.ndarray:
    """Clockwise in image coordinates, beginning near the image's top-left."""
    q = np.asarray(points, np.float32).reshape(4, 2)
    center = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - center[1], q[:, 0] - center[0]))]
    return np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0).copy()


class HeifError(ctypes.Structure):
    _fields_ = [("code", ctypes.c_int), ("subcode", ctypes.c_int), ("message", ctypes.c_char_p)]


@lru_cache(maxsize=1)
def heif_metadata_library():
    name = ctypes.util.find_library("heif")
    if not name:
        raise OSError("libheif is unavailable")
    lib = ctypes.CDLL(name)
    signatures = {
        "heif_context_alloc": ([], ctypes.c_void_p),
        "heif_context_free": ([ctypes.c_void_p], None),
        "heif_context_read_from_file": ([ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p], HeifError),
        "heif_context_get_primary_image_handle": ([ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)], HeifError),
        "heif_image_handle_release": ([ctypes.c_void_p], None),
        "heif_image_handle_get_number_of_metadata_blocks": ([ctypes.c_void_p, ctypes.c_char_p], ctypes.c_int),
        "heif_image_handle_get_list_of_metadata_block_IDs": ([ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_int], ctypes.c_int),
        "heif_image_handle_get_metadata_size": ([ctypes.c_void_p, ctypes.c_uint32], ctypes.c_size_t),
        "heif_image_handle_get_metadata": ([ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p], HeifError),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = arguments, result
    return lib


def read_camera_metadata(path: Path, width: int, height: int) -> dict:
    """Read only camera/focal tags. Never export GPS or unrelated private EXIF."""
    try:
        if path.suffix.lower() in {".heic", ".heif"}:
            lib = heif_metadata_library()
            context = lib.heif_context_alloc()
            if not context:
                raise OSError("libheif context allocation failed")
            handle = ctypes.c_void_p()
            try:
                if lib.heif_context_read_from_file(context, str(path).encode(), None).code:
                    raise OSError("libheif could not read metadata")
                if lib.heif_context_get_primary_image_handle(context, ctypes.byref(handle)).code:
                    raise OSError("libheif primary image handle failed")
                count = lib.heif_image_handle_get_number_of_metadata_blocks(handle, b"Exif")
                if count < 1:
                    return {"available": False, "reason": "no_exif"}
                ids = (ctypes.c_uint32 * count)()
                if lib.heif_image_handle_get_list_of_metadata_block_IDs(handle, b"Exif", ids, count) < 1:
                    return {"available": False, "reason": "no_exif_ids"}
                size = lib.heif_image_handle_get_metadata_size(handle, ids[0])
                if size < 8 or size > 16 * 1024 * 1024:
                    raise ValueError("Invalid EXIF block size")
                buffer = ctypes.create_string_buffer(size)
                if lib.heif_image_handle_get_metadata(handle, ids[0], buffer).code:
                    raise OSError("libheif metadata extraction failed")
                raw = buffer.raw
                offset = 4 + int.from_bytes(raw[:4], "big")
                exif = Image.Exif()
                exif.load(raw[offset:])
            finally:
                if handle.value:
                    lib.heif_image_handle_release(handle)
                lib.heif_context_free(context)
        else:
            with Image.open(path) as source:
                exif = source.getexif()
        tags = exif.get_ifd(34665)
        focal35 = float(tags.get(41989, 0))
        if not math.isfinite(focal35) or not 1 < focal35 < 2000:
            return {"available": False, "reason": "no_35mm_equivalent_focal_length"}
        focal_pixels = focal35 * math.hypot(width, height) / math.hypot(36, 24)
        return {"available": True, "camera_model": str(exif.get(272, "unknown")),
                "focal_length_35mm_mm": focal35, "focal_pixels_estimate": focal_pixels,
                "intrinsics_assumptions": "diagonal 35mm equivalence, centered principal point, square pixels; lens distortion not calibrated"}
    except (OSError, ValueError, SyntaxError, AttributeError, TypeError, KeyError) as exc:
        return {"available": False, "reason": type(exc).__name__}


def estimate_aspect_ratio(shape: tuple, points: np.ndarray, camera: dict | None = None):
    """Rectangle metric estimate from K^-1 H; projected edge fallback is approximate."""
    q = order_quad(points)
    height, width = shape[:2]
    if camera and camera.get("available"):
        focal = camera["focal_pixels_estimate"]
        intrinsic = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], float)
        unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
        homography = cv2.getPerspectiveTransform(unit, q)
        calibrated = np.linalg.solve(intrinsic, homography)
        a, b = calibrated[:, 0], calibrated[:, 1]
        ratio = float(np.linalg.norm(a) / np.linalg.norm(b))
        cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        angle_error = abs(math.degrees(math.acos(np.clip(cosine, -1, 1))) - 90)
        if math.isfinite(ratio) and .05 < ratio < 20 and angle_error < 10:
            return ratio, {"method": "exif_camera_rectangle_estimate", "source_axis_ratio": ratio,
                           "orthogonality_error_degrees": round(angle_error, 5), "physically_measured": False}
    edges = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
    ratio = float((edges[0] + edges[2]) / (edges[1] + edges[3]))
    return ratio, {"method": "projected_edge_length_approximation", "source_axis_ratio": ratio,
                   "physically_measured": False}


def expand_to_frame(image: np.ndarray, points: np.ndarray):
    """Fit bright frame outer edges around the detected blue-glass quadrilateral."""
    q = order_quad(points)
    center = q.mean(axis=0)
    height, width = image.shape[:2]
    lines, offsets_by_edge = [], []
    for start, end in zip(q, np.roll(q, -1, axis=0)):
        vector = end - start
        normal = np.array([vector[1], -vector[0]], float)
        normal /= np.linalg.norm(normal)
        if normal @ (center - (start + end) / 2) > 0:
            normal *= -1
        origins = start + np.linspace(.15, .85, 61)[:, None] * vector
        offsets = np.arange(0, 45)
        positions = np.rint(origins[:, None, :] + offsets[None, :, None] * normal).astype(int)
        valid = ((positions[:, :, 0] >= 0) & (positions[:, :, 0] < width) &
                 (positions[:, :, 1] >= 0) & (positions[:, :, 1] < height))
        positions[:, :, 0] = np.clip(positions[:, :, 0], 0, width - 1)
        positions[:, :, 1] = np.clip(positions[:, :, 1], 0, height - 1)
        values = image[positions[:, :, 1], positions[:, :, 0]].mean(axis=2)
        edge_points, found_offsets = [], []
        for origin, row, available in zip(origins, values, valid):
            bright = (row >= 195).astype(np.uint8)
            # Join the small dark groove between two ridges of the same frame.
            bright = cv2.morphologyEx(bright[None, :], cv2.MORPH_CLOSE, np.ones((1, 7), np.uint8))[0]
            indices = np.flatnonzero(bright & available)
            if not len(indices) or indices[0] > 27:
                continue
            first = int(indices[0]); last = first
            while last + 1 < len(bright) and bright[last + 1] and available[last + 1]:
                last += 1
            if last >= 43:
                continue
            offset = last + .5
            edge_points.append(origin + offset * normal)
            found_offsets.append(offset)
        if len(edge_points) < 25:
            return None, {"reason": "insufficient_outer_frame_support"}
        edge_points = np.asarray(edge_points, np.float32)
        vx, vy, x, y = cv2.fitLine(edge_points, cv2.DIST_HUBER, 0, .01, .01).ravel()
        lines.append((np.array([x, y]), np.array([vx, vy])))
        offsets_by_edge.append(round(float(np.median(found_offsets)), 3))
    corners = []
    for i in range(4):
        a, u = lines[i - 1]; b, v = lines[i]
        system = np.column_stack([u, -v])
        if abs(np.linalg.det(system)) < .05:
            return None, {"reason": "unstable_frame_intersection"}
        corners.append(a + np.linalg.solve(system, b - a)[0] * u)
    frame = np.asarray(corners, np.float32)
    if not cv2.isContourConvex(frame):
        return None, {"reason": "nonconvex_frame"}
    if (frame.min(axis=0) < 0).any() or frame[:, 0].max() >= width or frame[:, 1].max() >= height:
        return None, {"reason": "outer_frame_clipped_by_image"}
    old_area, new_area = cv2.contourArea(q), cv2.contourArea(frame)
    if not old_area < new_area < old_area * 1.35:
        return None, {"reason": "implausible_frame_expansion"}
    return frame, {"method": "bright_frame_outer_edge_fit", "median_offsets_preview_px": offsets_by_edge}


def quad_from_contour(contour: np.ndarray) -> np.ndarray | None:
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for epsilon in (0.008, 0.012, 0.018, 0.025):
        polygon = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            return order_quad(polygon)
    return None


def refine_quad(contour: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Fit each long contour edge, avoiding rounded cell corners and local notches."""
    points = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        vector = end - start
        length = float(np.linalg.norm(vector))
        projection = ((points - start) @ vector) / (length * length)
        distance = np.abs((points[:, 0] - start[0]) * vector[1] -
                          (points[:, 1] - start[1]) * vector[0]) / length
        selected = points[(projection > .05) & (projection < .95) & (distance < 5)]
        if len(selected) >= 8:
            vx, vy, x, y = cv2.fitLine(selected, cv2.DIST_HUBER, 0, .01, .01).ravel()
            lines.append((np.array([x, y]), np.array([vx, vy])))
        else:
            lines.append((start, vector / length))
    refined = []
    for i in range(4):
        a, u = lines[i - 1]
        b, v = lines[i]
        system = np.column_stack([u, -v])
        if abs(np.linalg.det(system)) < .05:
            return quad
        t = np.linalg.solve(system, b - a)[0]
        refined.append(a + t * u)
    refined = np.asarray(refined, np.float32)
    if np.max(np.linalg.norm(refined - quad, axis=1)) > 12:
        return quad
    return refined


def blue_mask(image: np.ndarray) -> np.ndarray:
    b, g, r = [channel.astype(np.int16) for channel in cv2.split(image)]
    return ((b - r > 8) & (b - g > -3) & (b > 40) & (r < 225)).astype(np.uint8)


def frame_evidence(image: np.ndarray, blue: np.ndarray, q: np.ndarray) -> list[dict]:
    """Sample outward edge profiles to distinguish flat cell gaps from frame ridges."""
    h, w = image.shape[:2]
    center = q.mean(axis=0)
    result = []
    for start, end in zip(q, np.roll(q, -1, axis=0)):
        vector = end - start
        normal = np.array([vector[1], -vector[0]], np.float32)
        normal /= np.linalg.norm(normal)
        if normal @ (center - (start + end) / 2) > 0:
            normal *= -1
        ts = np.linspace(.15, .85, 61)
        offsets = np.arange(-6, 42)
        positions = start + ts[:, None] * vector
        samples = np.rint(positions[:, None, :] + offsets[None, :, None] * normal).astype(int)
        samples[:, :, 0] = np.clip(samples[:, :, 0], 0, w - 1)
        samples[:, :, 1] = np.clip(samples[:, :, 1], 0, h - 1)
        blue_samples = blue[samples[:, :, 1], samples[:, :, 0]]
        gaps = []
        for row in blue_samples:
            longest = current = 0
            for value in row:
                current = current + 1 if not value else 0
                longest = max(longest, current)
            gaps.append(longest)
        profile = np.median(image[samples[:, :, 1], samples[:, :, 0]].mean(axis=2), axis=0)
        # A real metal profile often contains two bright ridges with a darker groove.
        # Examine the first border only; exclude more distant neighboring grid lines.
        ridge = 0.0
        for i in range(3, min(30, len(profile) - 3)):
            left = float(profile[max(0, i - 5):i].max())
            right = float(profile[i + 1:i + 6].max())
            if left > 190 and right > 190:
                ridge = max(ridge, min(left, right) - float(profile[i]))
        result.append({"gap_px": round(float(np.median(gaps)), 2),
                       "ridge_contrast": round(ridge, 2),
                       "inner_blue_fraction": round(float(blue_samples[:, :5].mean()), 4),
                       "frame_peak_intensity": round(float(profile[3:31].max()), 2)})
    return result


def geometry_candidates(image: np.ndarray, min_area: float) -> tuple[list[dict], Counter]:
    h, w = image.shape[:2]
    blue = blue_mask(image)
    # Closing bridges narrow cell grid lines, leaving wider metal frames intact.
    mask = cv2.morphologyEx(blue * 255, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    results, rejected = [], Counter()
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < h * w * min_area:
            continue
        x, y, cw, ch = cv2.boundingRect(contour)
        if x <= 3 or y <= 3 or x + cw >= w - 3 or y + ch >= h - 3:
            rejected["touches_image_boundary"] += 1
            continue
        quad = quad_from_contour(contour)
        if quad is None:
            rejected["not_quadrilateral"] += 1
            continue
        fill = area / max(cv2.contourArea(quad), 1)
        if fill < .88:
            rejected["irregular_or_merged_region"] += 1
            continue
        evidence = frame_evidence(image, blue, quad)
        if any(edge["gap_px"] < 18 and edge["ridge_contrast"] < 14
               for edge in evidence):
            rejected["weak_end_frame_possible_internal_cell_gap"] += 1
            continue
        if any(edge["inner_blue_fraction"] < .15 or edge["frame_peak_intensity"] < 190
               for edge in evidence):
            rejected["uncertain_glass_boundary_or_glare"] += 1
            continue
        refined = refine_quad(contour, quad)
        if (refined[:, 0].min() <= 3 or refined[:, 1].min() <= 3 or
                refined[:, 0].max() >= w - 4 or refined[:, 1].max() >= h - 4):
            rejected["refined_corners_touch_image_boundary"] += 1
            continue
        results.append({"quad": refined, "area_fraction": float(area / (h * w)),
                        "mask_fill": round(fill, 5), "frame_evidence": evidence,
                        "model_score": None})
    return sorted(results, key=lambda item: tuple(item["quad"].mean(axis=0)[::-1])), rejected


def separator_region_candidates(image: np.ndarray, min_area: float, camera: dict | None = None,
                                shape_reference: float = 1.0) -> tuple[list[dict], Counter]:
    """One main white-band-bounded region, matching the user-confirmed IMG_4931 ROI.

    The near-square shape reference ranks proposals, never sets their warp ratio.
    Multi-scale kernels preserve major separator bands while joining fine cell grids.
    There is no fallback to the whole image or fabricated corners.
    """
    h, w = image.shape[:2]
    b, g, r = [channel.astype(np.int16) for channel in cv2.split(image)]
    kernels = ((1, 1), (2, 2), (3, 1), (1, 3), (3, 3), (5, 3), (3, 5),
               (5, 5), (7, 3), (3, 7), (7, 5), (5, 7), (7, 7))
    proposals = []
    rejected = Counter()
    for color_threshold in (8, 12, 16):
        blue = ((b - r > color_threshold) & (b - g > -3) & (b > 40) & (r < 225)).astype(np.uint8)
        for kx, ky in kernels:
            mask = cv2.morphologyEx(blue * 255, cv2.MORPH_CLOSE, np.ones((ky, kx), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < h * w * max(min_area, .025):
                    continue
                x, y, cw, ch = cv2.boundingRect(contour)
                if min(x, y) <= 2 or x + cw >= w - 2 or y + ch >= h - 2:
                    rejected["touching_region_proposal"] += 1
                    continue
                quad = quad_from_contour(contour)
                if quad is None:
                    continue
                fill = area / max(cv2.contourArea(quad), 1)
                if fill < .84:
                    continue
                quad = refine_quad(contour, quad)
                if (quad.min(axis=0) <= 1).any() or quad[:, 0].max() >= w - 1 or quad[:, 1].max() >= h - 1:
                    continue
                ratio, ratio_info = estimate_aspect_ratio(image.shape, quad, camera)
                # Orientation-invariant template ranking; do not impose this ratio on pixels.
                shape_error = min(abs(math.log(ratio / shape_reference)),
                                  abs(math.log(ratio * shape_reference)))
                score = area / (h * w) * math.exp(-4 * shape_error)
                proposals.append({"quad": quad, "area_fraction": area / (h * w),
                                  "mask_fill": round(fill, 5), "selection_score": score,
                                  "selection_shape_reference": shape_reference,
                                  "selection_shape_error": shape_error,
                                  "selection_ratio_method": ratio_info["method"],
                                  "closing_kernel": [kx, ky], "blue_color_threshold": color_threshold,
                                  "target_definition": "user_confirmed_white_band_region",
                                  "model_score": None})
        if proposals:
            best = max(proposals, key=lambda item: item["selection_score"])
            if best["selection_shape_error"] < .15 and best["area_fraction"] > .10:
                break
    if not proposals:
        rejected["no_bounded_separator_region"] += 1
        return [], rejected
    proposals.sort(key=lambda item: -item["selection_score"])
    best = proposals[0]
    if best["selection_shape_error"] > .4:
        rejected["region_shape_not_supported_by_reference"] += 1
        return [], rejected
    return [best], rejected


class Sam3Backend:
    """Optional integration. Missing dependencies fail explicitly; no silent fallback."""
    def __init__(self, checkpoint: str | None, device: str, prompt: str, threshold: float):
        try:
            import torch
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
        except ImportError as exc:
            raise RuntimeError("SAM 3 dependencies are missing. See requirements-sam3.txt and README.md; "
                               "this run did not perform neural inference.") from exc
        if checkpoint and not Path(checkpoint).is_file():
            raise RuntimeError(f"SAM 3 checkpoint does not exist: {checkpoint}")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch, self.prompt, self.device = torch, prompt, device
        self.model = build_sam3_image_model(device=device, checkpoint_path=checkpoint)
        self.model.eval()
        self.processor = Sam3Processor(self.model, device=device, confidence_threshold=threshold)

    def detect(self, image: np.ndarray, min_area: float) -> tuple[list[dict], Counter]:
        h, w = image.shape[:2]
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        with self.torch.inference_mode():
            state = self.processor.set_image(rgb)
            output = self.processor.set_text_prompt(state=state, prompt=self.prompt)
        masks = output["masks"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy().reshape(-1)
        accepted, rejected = [], Counter()
        for mask, score in zip(masks, scores):
            mask = np.squeeze(mask)
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            mask = (mask > .5).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                rejected["empty_model_mask"] += 1
                continue
            contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(contour)
            if area < h * w * min_area:
                rejected["small_model_mask"] += 1
                continue
            x, y, cw, ch = cv2.boundingRect(contour)
            if x <= 3 or y <= 3 or x + cw >= w - 3 or y + ch >= h - 3:
                rejected["touches_image_boundary"] += 1
                continue
            quad = quad_from_contour(contour)
            if quad is None:
                rejected["not_quadrilateral"] += 1
                continue
            fill = area / max(cv2.contourArea(quad), 1)
            if fill < .88:
                rejected["irregular_or_merged_region"] += 1
                continue
            accepted.append({"quad": refine_quad(contour, quad), "model_score": float(score),
                             "mask_fill": round(fill, 5), "area_fraction": area / (h * w)})
        # Remove duplicate masks conservatively, retaining the higher model score.
        unique = []
        for candidate in sorted(accepted, key=lambda item: -item["model_score"]):
            for previous in unique:
                intersection, _ = cv2.intersectConvexConvex(candidate["quad"], previous["quad"])
                union = cv2.contourArea(candidate["quad"]) + cv2.contourArea(previous["quad"]) - intersection
                if intersection / max(union, 1) > .7:
                    rejected["duplicate_model_mask"] += 1
                    break
            else:
                unique.append(candidate)
        return sorted(unique, key=lambda item: tuple(item["quad"].mean(axis=0)[::-1])), rejected


def rectify(image: np.ndarray, points: np.ndarray, ratio: float | None, long_edge: int,
            orientation: str = "source", camera: dict | None = None):
    q = order_quad(points)
    if ratio is None:
        ratio, _ = estimate_aspect_ratio(image.shape, q, camera)
    if (orientation == "landscape" and ratio < 1) or (orientation == "portrait" and ratio > 1):
        q = np.roll(q, -1, axis=0).copy()
        ratio = 1 / ratio
    width = long_edge if ratio >= 1 else max(2, round(long_edge * ratio))
    height = long_edge if ratio <= 1 else max(2, round(long_edge / ratio))
    destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    matrix = cv2.getPerspectiveTransform(q, destination)
    crop = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR)
    return crop, q, matrix


def save_jpeg(path: Path, image: np.ndarray, quality: int = 94):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise RuntimeError(f"Failed to write {path}")


def make_contact_sheets(output: Path, records: list[dict]):
    destination = output / "contact_sheets"
    destination.mkdir(exist_ok=True)
    for page, begin in enumerate(range(0, len(records), 20), 1):
        canvas = Image.new("RGB", (1500, 1340), "#eeeeee")
        draw = ImageDraw.Draw(canvas)
        for i, record in enumerate(records[begin:begin + 20]):
            x, y = (i % 5) * 300, (i // 5) * 335
            draw.text((x + 7, y + 4), f'{record["source_name"]} | accepted={len(record["panels"])}', fill="black")
            overlay = output / record["overlay"]
            if overlay.exists():
                with Image.open(overlay) as source:
                    tile = source.copy()
                tile.thumbnail((294, 306))
                canvas.paste(tile, (x + (300 - tile.width) // 2, y + 23 + (306 - tile.height) // 2))
        canvas.save(destination / f"overview_{page:02d}.jpg", quality=90)


def make_report(output: Path, records: list[dict], summary: dict):
    cards = []
    for record in records:
        count = len(record["panels"])
        links = " ".join(
            f'<a href="{html.escape(p["file"], quote=True)}">'
            f'<img class="crop" loading="lazy" src="thumbnails/{html.escape(Path(p["file"]).name, quote=True)}" '
            f'alt="校正后的组件 {i + 1}"><span>组件 {i + 1}</span></a>'
            for i, p in enumerate(record["panels"]))
        rejected = "；".join(f"{key}: {value}" for key, value in record["rejected"].items())
        error = f'<p class="error">{html.escape(record["error"])}</p>' if record.get("error") else ""
        status = "exported" if count else "skipped"
        cards.append(f'''<article data-status="{status}" data-name="{html.escape(record['source_name'])}">
<h2>{html.escape(record['source_name'])} · 导出 {count} 块</h2>
<a href="{html.escape(record['overlay'], quote=True)}"><img loading="lazy" src="{html.escape(record['overlay'], quote=True)}" alt="边界叠加图"></a>
<div class="crops">{links or '没有通过检查的完整候选组件'}</div>
<details><summary>筛选记录与坐标</summary><p>{html.escape(rejected)}</p>
<a href="metadata/{record['id']}.json">JSON 元数据</a></details>{error}</article>''')
    template = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>光伏组件自动提取结果</title>
<style>body{font:16px/1.6 system-ui,sans-serif;margin:0;background:#f4f6f8;color:#172033}
header{padding:24px;max-width:1200px;margin:auto}h1{font-size:27px}h2{font-size:17px}
.notice{padding:14px;background:#fff1ce;border-radius:8px}nav{display:flex;gap:12px;margin:18px 0;flex-wrap:wrap}
button,input{font:inherit;padding:7px 12px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:18px;padding:0 24px 24px;max-width:1600px;margin:auto}
article{padding:14px;background:white;border-radius:10px;box-shadow:0 2px 12px #182a4210}img{width:100%;height:330px;object-fit:contain;background:#e9edf2}a{color:#1759ac}p{overflow-wrap:anywhere}.error{color:#9a2020}
.crops{display:flex;gap:10px;margin:12px 0}.crops a{text-align:center}.crop{display:block;width:240px;height:150px;max-width:100%}.crops{flex-wrap:wrap}[hidden]{display:none!important}</style><header><h1>光伏组件自动提取与透视校正</h1>
<p>处理 __IMAGES__ 张照片，导出 __PANELS__ 个候选组件；__SKIPPED__ 张无通过检查的候选，__ERRORS__ 张处理失败。</p>
<div class="notice">实际执行方法：<strong>__BACKEND__</strong>。比例：__RATIO__（__RATIO_NOTE__）。展示方向：__ORIENTATION__。
结果未经人工逐张核验；几何筛选通过不代表识别正确。原图未修改。绿色为导出范围，黄色为序号。__BOUNDARY__</div>
<nav><button data-filter="all">全部</button><button data-filter="exported">有导出</button><button data-filter="skipped">未导出</button>
<input id="search" placeholder="按文件名搜索" aria-label="按文件名搜索"><a href="summary.json">运行摘要</a><a href="manifest.csv">清单 CSV</a></nav></header>
<main>__CARDS__</main><script>let filter='all';const search=document.querySelector('#search');
function apply(){for(const card of document.querySelectorAll('article'))card.hidden=!(filter==='all'||card.dataset.status===filter)||!card.dataset.name.toLowerCase().includes(search.value.toLowerCase())}
for(const button of document.querySelectorAll('[data-filter]'))button.addEventListener('click',()=>{filter=button.dataset.filter;apply()});search.addEventListener('input',apply);</script></html>'''
    replacements = {"__IMAGES__": str(summary["image_count"]), "__PANELS__": str(summary["panel_count"]),
                    "__SKIPPED__": str(summary["no_accepted_panel_count"]), "__ERRORS__": str(summary["error_count"]),
                    "__BACKEND__": html.escape(summary["backend"]), "__RATIO__": "逐块自动估算" if summary["aspect_ratio_mode"] == "auto" else str(summary["aspect_ratio_width_over_height"]),
                    "__ORIENTATION__": {"source": "保持原图方向", "landscape": "横向", "portrait": "竖向"}[summary["orientation"]],
                    "__RATIO_NOTE__": "按相机信息估算；缺失时用投影边长近似，尚非实测尺寸" if summary["aspect_ratio_mode"] == "auto" else ("暂定比例，尚非实际尺寸验证" if summary["aspect_ratio_assumed"] else "用户指定比例"),
                    "__BOUNDARY__": "按用户确认的白色分隔带区域提取，每张源照片导出一个主体目标，不等同于整块金属框组件。" if summary.get("target") == "separator-region" else ("包含估计的金属外框，整块组件不拆分。" if summary["boundary"] == "frame" else "提取玻璃/电池区域内沿，不含金属外框。") if summary["backend"] == "geometry" else "SAM 3 掩膜近似四边形范围。",
                    "__CARDS__": "\n".join(cards)}
    for key, value in replacements.items():
        template = template.replace(key, value)
    (output / "review.html").write_text(template, encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("database/Guangfu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("geometry", "sam3"), default="geometry")
    parser.add_argument("--sample", type=int, help="Uniformly sample N files; omit to process all")
    parser.add_argument("--target", choices=("module", "separator-region"), default="separator-region", help="module: complete frame; separator-region: one main user-confirmed white-band ROI per image")
    parser.add_argument("--region-shape-reference", type=float, default=1.0, help="Proposal ranking reference for separator-region; never fixes the output ratio")
    parser.add_argument("--preview-long-edge", type=int, default=1200)
    parser.add_argument("--output-long-edge", type=int, default=1600)
    parser.add_argument("--aspect-ratio", default="auto", help="auto (default): estimate per module; or source-axis width / height")
    parser.add_argument("--orientation", choices=("source", "landscape", "portrait"), default="landscape")
    parser.add_argument("--boundary", choices=("glass", "frame"), default="glass", help="Module-mode ROI; separator-region uses its white-band boundary")
    parser.add_argument("--ratio-confirmed", action="store_true", help="Only use when the aspect ratio is physically known")
    parser.add_argument("--min-area", type=float, default=.015)
    parser.add_argument("--checkpoint", help="Local SAM 3 checkpoint; otherwise official downloader is used")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--prompt", default="solar panel")
    parser.add_argument("--model-threshold", type=float, default=.5)
    parser.add_argument("--resume", action="store_true", help="Reuse only matching source hashes and run settings")
    args = parser.parse_args(argv)
    if args.aspect_ratio == "auto":
        args.aspect_ratio = None
        if args.ratio_confirmed:
            parser.error("--ratio-confirmed requires a numeric physical aspect ratio")
    else:
        try:
            args.aspect_ratio = float(args.aspect_ratio)
        except ValueError:
            parser.error("--aspect-ratio must be auto or a number")
        if not .05 <= args.aspect_ratio <= 20:
            parser.error("--aspect-ratio must be between .05 and 20")
    if not math.isfinite(args.region_shape_reference) or not .2 <= args.region_shape_reference <= 5:
        parser.error("--region-shape-reference must be between .2 and 5")
    if args.target == "separator-region" and args.backend != "geometry":
        parser.error("--target separator-region currently supports geometry only")
    if min(args.preview_long_edge, args.output_long_edge) < 128:
        parser.error("image long edges must be >= 128")
    if args.sample is not None and args.sample < 1:
        parser.error("--sample must be positive")
    if not 0 < args.min_area < 1 or not 0 < args.model_threshold < 1:
        parser.error("area and model thresholds must be between 0 and 1")
    return args


def run(args) -> dict:
    cv2.setNumThreads(2)
    if not args.input.is_dir():
        raise RuntimeError(f"Input directory not found: {args.input}")
    files = sorted(path for path in args.input.rglob("*") if path.suffix.lower() in EXTENSIONS and path.is_file())
    if not files:
        raise RuntimeError("No supported images found")
    if args.sample and len(files) > args.sample:
        indices = np.linspace(0, len(files) - 1, args.sample).round().astype(int)
        files = [files[i] for i in indices]
    output = args.output.resolve()
    source_root = args.input.resolve()
    if output == source_root or output.is_relative_to(source_root):
        raise RuntimeError("Output must be outside the source directory")
    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    checkpoint_hash = None
    if checkpoint and checkpoint.is_file():
        with checkpoint.open("rb") as stream:
            checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = {"version": VERSION, "backend": args.backend, "preview_long_edge": args.preview_long_edge,
                "output_long_edge": args.output_long_edge, "aspect_ratio": args.aspect_ratio,
                "aspect_ratio_assumed": args.aspect_ratio is not None and not args.ratio_confirmed,
                "aspect_ratio_mode": "auto" if args.aspect_ratio is None else "fixed",
                "orientation": args.orientation, "boundary": args.boundary, "min_area": args.min_area,
                "target": args.target, "region_shape_reference": args.region_shape_reference,
                "prompt": args.prompt if args.backend == "sam3" else None,
                "checkpoint_sha256": checkpoint_hash,
                "model_threshold": args.model_threshold if args.backend == "sam3" else None}
    if output.exists() and any(output.iterdir()):
        if not args.resume:
            raise RuntimeError("Output is nonempty. Choose a new directory, or use --resume with identical settings.")
        previous_settings = output / "settings.json"
        if not previous_settings.exists() or json.loads(previous_settings.read_text()) != settings:
            raise RuntimeError("Resume settings differ or are missing. Choose a new output directory.")
    model = Sam3Backend(args.checkpoint, args.device, args.prompt, args.model_threshold) if args.backend == "sam3" else None
    output.mkdir(parents=True, exist_ok=True)
    for name in ("panels", "overlays", "metadata", "thumbnails"):
        (output / name).mkdir(exist_ok=True)
    (output / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    start = time.monotonic()
    records = []
    for index, path in enumerate(files, 1):
        relative = str(path.relative_to(args.input))
        file_id = path.stem + "_" + hashlib.sha256(relative.encode()).hexdigest()[:8]
        with path.open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        metadata = output / "metadata" / (file_id + ".json")
        if args.resume and metadata.exists():
            record = json.loads(metadata.read_text())
            expected = [record["overlay"]] + [panel["file"] for panel in record["panels"]]
            if (record["source_sha256"] == source_hash and not record.get("error") and
                    all((output / name).is_file() for name in expected)):
                records.append(record)
                print(f"[{index}/{len(files)}] {path.name}: cached {len(record['panels'])}", flush=True)
                continue
        record = {"id": file_id, "source_name": path.name, "source_path": str(path.resolve()),
                  "source_relative_path": relative, "source_sha256": source_hash, "backend": args.backend,
                  "target": args.target,
                  "boundary_definition": "user_confirmed_white_band_region" if args.target == "separator-region" else (("frame_outer_edge_estimate" if args.boundary == "frame" else "glass_inner_edge") if args.backend == "geometry" else "model_mask_quad"),
                  "aspect_ratio_width_over_height": args.aspect_ratio, "aspect_ratio_assumed": args.aspect_ratio is not None and not args.ratio_confirmed,
                  "aspect_ratio_mode": "auto" if args.aspect_ratio is None else "fixed", "orientation": args.orientation,
                  "coordinate_system": "oriented original image, x rightward / y downward",
                  "overlay": "overlays/" + file_id + ".jpg", "panels": [], "rejected": {}, "error": None}
        try:
            image = read_image(path)
            h, w = image.shape[:2]
            preview = resize_image(image, args.preview_long_edge)
            ph, pw = preview.shape[:2]
            record["source_size"] = [w, h]
            record["preview_size"] = [pw, ph]
            camera = read_camera_metadata(path, w, h) if args.aspect_ratio is None or args.target == "separator-region" else {"available": False, "reason": "fixed_ratio_requested"}
            record["camera_metadata"] = camera
            if model:
                candidates, rejected = model.detect(preview, args.min_area)
            elif args.target == "separator-region":
                preview_camera = dict(camera)
                if preview_camera.get("available"):
                    preview_camera["focal_pixels_estimate"] *= pw / w
                candidates, rejected = separator_region_candidates(preview, args.min_area, preview_camera,
                                                                   args.region_shape_reference)
            else:
                candidates, rejected = geometry_candidates(preview, args.min_area)
            overlay = preview.copy()
            for candidate in candidates:
                glass_quad = candidate["quad"].copy()
                frame_info = None
                if args.backend == "geometry" and args.boundary == "frame" and args.target == "module":
                    frame_quad, frame_info = expand_to_frame(preview, glass_quad)
                    if frame_quad is None:
                        rejected[frame_info["reason"]] += 1
                        continue
                    candidate = {**candidate, "quad": frame_quad}
                full_quad = candidate["quad"] * np.float32([w / pw, h / ph])
                if args.aspect_ratio is None:
                    ratio, ratio_info = estimate_aspect_ratio(image.shape, full_quad, camera)
                else:
                    ratio, ratio_info = args.aspect_ratio, {"method": "user_fixed_ratio", "source_axis_ratio": args.aspect_ratio,
                                                            "physically_measured": args.ratio_confirmed}
                crop, oriented_quad, matrix = rectify(image, full_quad, ratio, args.output_long_edge, args.orientation)
                panel_index = len(record["panels"]) + 1
                name = f"panels/{file_id}_panel_{panel_index:02d}.jpg"
                save_jpeg(output / name, crop, quality=96)
                thumbnail = resize_image(crop, 360)
                save_jpeg(output / "thumbnails" / Path(name).name, thumbnail, quality=86)
                panel_record = {key: value for key, value in candidate.items() if key != "quad"}
                panel_record.update({"file": name, "corners_source": oriented_quad.tolist(),
                                     "corner_order": "destination top-left, top-right, bottom-right, bottom-left",
                                     "homography_source_to_output": matrix.tolist(),
                                     "output_size": [crop.shape[1], crop.shape[0]],
                                     "output_aspect_ratio": float(crop.shape[1] / crop.shape[0]),
                                     "ratio_estimation": ratio_info, "frame_estimation": frame_info,
                                     "glass_corners_source": (glass_quad * np.float32([w / pw, h / ph])).tolist(),
                                     "review_status": "unreviewed_automatic_candidate"})
                record["panels"].append(panel_record)
                points = np.rint(candidate["quad"]).astype(np.int32)
                cv2.polylines(overlay, [points], True, (40, 235, 70), 3, cv2.LINE_AA)
                for point in points:
                    cv2.circle(overlay, tuple(point), 5, (0, 220, 255), -1, cv2.LINE_AA)
                center = np.rint(points.mean(axis=0)).astype(int)
                cv2.putText(overlay, str(panel_index), tuple(center), cv2.FONT_HERSHEY_SIMPLEX,
                            1.1, (0, 230, 255), 3, cv2.LINE_AA)
            record["rejected"] = dict(rejected)
            ratio_label = "auto" if args.aspect_ratio is None else f"{args.aspect_ratio:g}"
            banner = f"{args.backend} | accepted={len(record['panels'])} | ratio={ratio_label} | {args.orientation}"
            cv2.rectangle(overlay, (0, 0), (min(pw, 720), 31), (20, 20, 20), -1)
            cv2.putText(overlay, banner, (7, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            save_jpeg(output / record["overlay"], overlay, quality=92)
        except (OSError, RuntimeError, ValueError, cv2.error, subprocess.SubprocessError) as exc:
            record["error"] = str(exc)
            fallback = np.full((256, 512, 3), 235, np.uint8)
            cv2.putText(fallback, "Processing failed: see JSON", (10, 128), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 150), 2)
            save_jpeg(output / record["overlay"], fallback)
        metadata.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        records.append(record)
        print(f"[{index}/{len(files)}] {path.name}: accepted={len(record['panels'])}" +
              (f" ERROR: {record['error']}" if record["error"] else ""), flush=True)
    totals = Counter()
    for record in records:
        totals.update(record["rejected"])
    summary = {"version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
               "backend": args.backend, "neural_inference_performed": args.backend == "sam3",
               "input_root": str(args.input.resolve()), "output_root": str(output),
               "image_count": len(records), "panel_count": sum(len(r["panels"]) for r in records),
               "images_with_panels": sum(bool(r["panels"]) for r in records),
               "no_accepted_panel_count": sum(not r["panels"] and not r["error"] for r in records),
               "error_count": sum(bool(r["error"]) for r in records), "rejection_totals": dict(totals),
               "aspect_ratio_width_over_height": args.aspect_ratio, "aspect_ratio_assumed": args.aspect_ratio is not None and not args.ratio_confirmed,
               "aspect_ratio_mode": "auto" if args.aspect_ratio is None else "fixed",
               "orientation": args.orientation, "boundary": "white_separator_region" if args.target == "separator-region" else args.boundary,
               "target": args.target, "region_shape_reference": args.region_shape_reference,
               "missing_sources": [r["source_name"] for r in records if not r["panels"]],
               "ratio_estimation_methods": dict(Counter(p["ratio_estimation"]["method"] for r in records for p in r["panels"])),
               "review_status": "unreviewed_automatic_candidates", "elapsed_seconds": round(time.monotonic() - start, 2)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("source", "backend", "accepted_panels", "status", "metadata", "overlay"))
        writer.writeheader()
        for r in records:
            writer.writerow({"source": r["source_name"], "backend": args.backend, "accepted_panels": len(r["panels"]),
                             "status": "error" if r["error"] else ("exported" if r["panels"] else "no_accepted_candidate"),
                             "metadata": f"metadata/{r['id']}.json", "overlay": r["overlay"]})
    make_contact_sheets(output, records)
    make_report(output, records, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main(argv=None):
    args = parse_args(argv)
    try:
        summary = run(args)
    except (RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 1 if summary["error_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
