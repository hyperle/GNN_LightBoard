"""Training-free PV surface inspection with explicit geometric/statistical uncertainty.

The CPU implementation uses cell-conditioned rank correspondences inspired by FCA,
not the original authors' learned-feature benchmark configuration. Cross-image
scores use handcrafted descriptors and are explicitly not an official MuSc run.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import math
import hashlib
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage, signal, special

VERSION = '0.1.0'


@dataclass
class AxisGrid:
    positions: list[float]
    period: float
    count: int
    score: float
    support: float
    residual_fraction: float
    prominence: float
    reliable: bool


def _axis_projection(image: np.ndarray, axis: int) -> np.ndarray:
    # Long bright separators are distinguished from thin fingers by projection.
    white = image.min(axis=2).astype(np.float32)
    threshold = 180.
    projection = (white >= threshold).mean(axis=axis).astype(np.float32)
    return ndimage.gaussian_filter1d(projection, .8)


def fit_axis(projection: np.ndarray, max_cells: int = 24) -> AxisGrid | None:
    """Fit a complete repeated lattice; reject flat/nonperiodic evidence."""
    p = np.asarray(projection, np.float64)
    length = len(p)
    if length < 96 or np.ptp(p) < .035:
        return None
    peaks, props = signal.find_peaks(p, prominence=.018,
                                     distance=max(3, round(length / 180)))
    if len(peaks) < 2:
        return None
    amplitudes = props['prominences']
    interior = (peaks > .025 * length) & (peaks < .975 * length)
    peaks, amplitudes = peaks[interior], amplitudes[interior]
    if len(peaks) < 2:
        return None
    baseline = float(np.median(p))
    candidates = []
    for count in range(3, min(max_cells, length // 15) + 1):
        period = (length - 1) / count
        offset = 0.
        matched = None
        for _ in range(3):
            indices = np.arange(1, count)
            predicted = offset + indices * period
            distances = np.abs(predicted[:, None] - peaks[None, :])
            nearest = distances.argmin(axis=1)
            observed = peaks[nearest]
            good = distances[np.arange(len(indices)), nearest] < .13 * period
            if good.sum() < max(2, .55 * len(indices)):
                break
            weights = np.sqrt(amplitudes[nearest[good]])
            fitted = np.polyfit(indices[good], observed[good], 1, w=weights)
            if abs(fitted[0] / ((length - 1) / count) - 1) > .045:
                break
            period, offset = map(float, fitted)
            matched = (indices, predicted, nearest, observed, good)
        if matched is None:
            continue
        indices = np.arange(1, count)
        predicted = offset + indices * period
        distances = np.abs(predicted[:, None] - peaks[None, :])
        nearest = distances.argmin(axis=1)
        observed = peaks[nearest]
        errors = distances[np.arange(len(indices)), nearest]
        good = errors < .09 * period
        support = float(good.mean())
        if good.sum() < 2:
            continue
        heights = np.maximum(p[observed] - baseline, 0)
        heights[~good] = 0
        # Reward explaining separator evidence rather than selecting a sublattice.
        covered = np.min(np.abs(peaks[:, None] - predicted[None, :]), axis=1) < .09 * period
        recall = float(amplitudes[covered].sum() / (amplitudes.sum() + 1e-9))
        contrast = float(np.mean(heights))
        residual = float(np.sqrt(np.mean(errors[good] ** 2)) / period)
        endpoint_error = max(abs(offset), abs(offset + count * period - (length - 1))) / period
        score = contrast * math.sqrt(recall) * support / (1 + 3 * residual + .1 * endpoint_error)
        positions = offset + np.arange(count + 1) * period
        # Snap supported internal separators; fit endpoints are never invented far outside the image.
        positions[1:-1][good] = observed[good]
        reliable = support >= .8 and residual < .035 and endpoint_error < .22 and contrast > .06
        grid = AxisGrid(positions.tolist(), period, count, score, support, residual, contrast, reliable)
        candidates.append(grid)
    return max(candidates, key=lambda g: g.score) if candidates else None


def recover_lattice(image: np.ndarray) -> dict:
    if image is None or image.ndim != 3:
        raise ValueError('Expected a BGR image')
    x = fit_axis(_axis_projection(image, 0))
    y = fit_axis(_axis_projection(image, 1))
    reliable = bool(x and y and x.reliable and y.reliable)
    reason = None if reliable else 'insufficient_or_inconsistent_separator_evidence'
    quarters = 1 if x and y and x.count > y.count else 0
    # Resolve the half-turn ambiguity deterministically. Without this step,
    # a 90-degree input turn can become a 180-degree change of feature phase.
    canonical = np.rot90(image, quarters)
    thumb = cv2.resize(np.ascontiguousarray(canonical), (32, 48), interpolation=cv2.INTER_AREA)
    luminance = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).astype(np.float64)
    direction = np.linspace(-1, 1, 48)[:, None] + .37*np.linspace(-1, 1, 32)[None, :]
    moment = float((luminance * direction).sum())
    if moment < 0 or (abs(moment) < 1e-8 and
                     hashlib.sha256(canonical.tobytes()).digest() >
                     hashlib.sha256(np.rot90(canonical, 2).tobytes()).digest()):
        quarters += 2
    canonical = np.ascontiguousarray(np.rot90(image, quarters))
    canonical_x = fit_axis(_axis_projection(canonical, 0))
    canonical_y = fit_axis(_axis_projection(canonical, 1))
    reliable = bool(reliable and canonical_x and canonical_y and canonical_x.reliable and canonical_y.reliable)
    if not reliable:
        reason = 'insufficient_or_inconsistent_separator_evidence'
    return {'x': asdict(x) if x else None, 'y': asdict(y) if y else None,
            'canonical_x': asdict(canonical_x) if canonical_x else None,
            'canonical_y': asdict(canonical_y) if canonical_y else None,
            'reliable': reliable, 'uncertainty': reason,
            'rotation_quarters': quarters,
            'half_turn_orientation_rule': 'signed_low_resolution_luminance_moment_with_hash_tiebreak'}


def loo_median(values: np.ndarray) -> np.ndarray:
    """Exact leave-one-out median on axis 0, including ties, without n^2 copies."""
    a = np.asarray(values, np.float32)
    n = len(a)
    if n < 3:
        raise ValueError('At least three reference units are required')
    k = n // 2
    if n % 2 == 0:
        parts = np.partition(a, [k - 1, k], axis=0)
        low, high = parts[k - 1], parts[k]
        return np.where(a <= low, high, low)
    parts = np.partition(a, [k - 1, k, k + 1], axis=0)
    low, mid, high = parts[k - 1:k + 2]
    return np.where(a <= low, (mid + high) / 2,
                    np.where(a >= high, (low + mid) / 2, (low + high) / 2))


def pack_cells(image: np.ndarray, lattice: dict, width: int = 128, height: int = 48) -> dict:
    """Canonicalize complete units and retain invertible raster/translation mappings."""
    if not lattice['reliable']:
        raise ValueError('Lattice is uncertain; refusing to fabricate comparable cells')
    quarters = lattice['rotation_quarters']
    rotated = np.ascontiguousarray(np.rot90(image, quarters))
    xs = np.asarray(lattice['canonical_x']['positions'])
    ys = np.asarray(lattice['canonical_y']['positions'])
    cells, records, validity = [], [], []
    source_valid = np.ones(rotated.shape[:2], np.uint8)
    source_valid[:2] = source_valid[-2:] = 0
    source_valid[:, :2] = source_valid[:, -2:] = 0
    for row in range(len(ys) - 1):
        for col in range(len(xs) - 1):
            left, right = float(xs[col]), float(xs[col + 1])
            top, bottom = float(ys[row]), float(ys[row + 1])
            dx, dy = right - left, bottom - top
            if dx < .8*np.median(np.diff(xs)) or dy < .8*np.median(np.diff(ys)):
                continue
            transform = np.float32([[width/dx, 0, -left*width/dx],
                                    [0, height/dy, -top*height/dy]])
            cells.append(cv2.warpAffine(rotated, transform, (width, height),
                                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101))
            validity.append(cv2.warpAffine(source_valid, transform, (width, height),
                                           flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT))
            records.append({'row': row, 'col': col,
                            'box': [max(0, math.floor(left)), max(0, math.floor(top)),
                                    min(rotated.shape[1], math.ceil(right)),
                                    min(rotated.shape[0], math.ceil(bottom))],
                            'bounds': [left, top, right, bottom],
                            'shift': [0., 0.], 'alignment_response': 0.})
    if len(cells) < 12:
        raise ValueError('Too few complete repeated units')
    cells = np.asarray(cells, np.uint8)
    grays = np.asarray([cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) for c in cells], np.float32)
    reference = np.median(grays, axis=0).astype(np.float32)
    reference = cv2.Sobel(reference, cv2.CV_32F, 1, 0, ksize=3)
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    valid = np.asarray(validity, np.uint8)
    for i, gray in enumerate(grays):
        derivative = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        shift, response = cv2.phaseCorrelate(reference.copy(), derivative, window)
        dx, dy = shift
        records[i]['alignment_response'] = float(response)
        # Periodic fingers produce aliases: accept only a small, supported displacement.
        if valid[i].mean() > .995 and response > .12 and abs(dx) <= 2.0 and abs(dy) <= 1.5:
            transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
            cells[i] = cv2.warpAffine(cells[i], transform, (width, height),
                                      flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            valid[i] = cv2.warpAffine(valid[i].copy(), transform, (width, height),
                                      flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
            records[i]['shift'] = [float(dx), float(dy)]
    features = np.asarray([cv2.cvtColor(c, cv2.COLOR_BGR2LAB) for c in cells], np.float32) / 255.
    return {'cells': cells, 'features': features, 'valid': valid,
            'records': records, 'rotation_quarters': quarters,
            'rotated_shape': rotated.shape[:2], 'source_shape': image.shape[:2],
            'canonical_size': [width, height]}


def unpack_cells(values: np.ndarray, pack: dict, interpolation: int = cv2.INTER_LINEAR) -> tuple[np.ndarray, np.ndarray]:
    """Undo cell alignment and orientation; return a raster and its real coverage."""
    values = np.asarray(values, np.float32)
    trailing = values.shape[3:]
    target = np.zeros((*pack['rotated_shape'], *trailing), np.float32)
    weight = np.zeros(pack['rotated_shape'], np.float32)
    h, w = values.shape[1:3]
    for i, record in enumerate(pack['records']):
        dx, dy = record['shift']
        undo = np.float32([[1, 0, dx], [0, 1, dy]])
        restored = cv2.warpAffine(values[i], undo, (w, h), flags=interpolation,
                                   borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpAffine(pack['valid'][i], undo, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT)
        x0, y0, x1, y1 = record['box']
        size = (x1 - x0, y1 - y0)
        left, top, right, bottom = record['bounds']
        local_transform = np.float32([[(right-left)/w,0,left-x0],
                                      [0,(bottom-top)/h,top-y0]])
        restored = cv2.warpAffine(restored,local_transform,size,flags=interpolation,
                                   borderMode=cv2.BORDER_CONSTANT)
        valid = cv2.warpAffine(valid,local_transform,size,flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT).astype(np.float32)
        region = target[y0:y1, x0:x1]
        region += restored * (valid[..., None] if trailing else valid)
        weight[y0:y1, x0:x1] += valid
    target /= np.maximum(weight[..., None] if trailing else weight, 1)
    return np.ascontiguousarray(np.rot90(target, -pack['rotation_quarters'])), \
        np.ascontiguousarray(np.rot90(weight > 0, -pack['rotation_quarters']))


def rank_correspondence_map(features: np.ndarray, patch_sizes=(5, 9), stride: int = 4) -> np.ndarray:
    """Cell/phase-conditioned FCA adaptation: rank, leave-one-out reference, unrank.

    Each pixel receives its own rank-correspondence error, not a patch-wide
    Wasserstein scalar. Windows overlap with Gaussian weights. This is explicitly
    a structural adaptation with Lab features, not the original benchmark code.
    """
    n, height, width, channels = features.shape
    output = np.zeros((n, height, width), np.float32)
    for size in patch_sizes:
        radius = size // 2
        padded = np.pad(features, ((0, 0), (radius, radius), (radius, radius), (0, 0)), mode='reflect')
        windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size), axis=(1, 2))
        windows = windows[:, ::stride, ::stride]
        ny, nx = windows.shape[1:3]
        windows = windows.reshape(n, ny * nx, channels, size * size)
        order = np.argsort(windows, axis=-1, kind='stable')
        ranked = np.take_along_axis(windows, order, axis=-1)
        reference = loo_median(ranked)
        contributions = (ranked - reference) ** 2
        unsorted = np.empty_like(contributions)
        np.put_along_axis(unsorted, order, contributions, axis=-1)
        unsorted = unsorted.mean(axis=2).reshape(n, ny, nx, size, size)
        coordinates = np.arange(size) - radius
        weights = np.exp(-(coordinates[:, None] ** 2 + coordinates[None, :] ** 2) / (2 * (size / 3) ** 2))
        accumulation = np.zeros((n, height + 2 * radius, width + 2 * radius), np.float32)
        mass = np.zeros((height + 2 * radius, width + 2 * radius), np.float32)
        for dy in range(size):
            for dx in range(size):
                sy = slice(dy, dy + ny * stride, stride)
                sx = slice(dx, dx + nx * stride, stride)
                accumulation[:, sy, sx] += unsorted[..., dy, dx] * weights[dy, dx]
                mass[sy, sx] += weights[dy, dx]
        output += accumulation[:, radius:radius + height, radius:radius + width] / np.maximum(
            mass[radius:radius + height, radius:radius + width], 1e-9)
    return np.sqrt(output / len(patch_sizes))


def residual_significance(features: np.ndarray, valid: np.ndarray, batch_size: int = 1,
                          scales=(0., 1.5, 4.), noise_floor: float = 2 / 255) -> dict:
    """Approximate a-contrario statistic; report null diagnostics, never a guarantee."""
    reference = loo_median(features)
    residual = features - reference
    residual[~valid.astype(bool)] = 0
    max_z = np.zeros(features.shape[:3], np.float32)
    scale_index = np.zeros(features.shape[:3], np.uint8)
    tail_counts, total_counts = 0, 0
    for level, sigma in enumerate(scales):
        if sigma:
            filtered = ndimage.gaussian_filter(residual, (0, sigma, sigma, 0))
            mass = ndimage.gaussian_filter(valid[..., None].astype(np.float32), (0, sigma, sigma, 0))
            filtered /= np.maximum(mass, .05)
        else:
            filtered = residual
        center = np.median(filtered, axis=0)
        spread = np.maximum(1.4826 * np.median(np.abs(filtered - center), axis=0), noise_floor)
        z = np.abs(filtered - center) / spread
        local = z.max(axis=-1)
        scale_index[local > max_z] = level
        max_z = np.maximum(local, max_z)
        tail_counts += int(((z > 3) & valid[..., None].astype(bool)).sum())
        total_counts += int(valid.sum()) * features.shape[-1]
    tests = int(valid.sum()) * features.shape[-1] * len(scales) * max(1, batch_size)
    log_nfa = math.log(max(1, tests)) + math.log(2) + special.log_ndtr(-max_z)
    log_nfa[~valid.astype(bool)] = math.inf
    diagnostic_tail = tail_counts / max(1, total_counts)
    return {'z': max_z, 'log10_nfa': (log_nfa / math.log(10)).astype(np.float32),
            'scale_index': scale_index,
            'null_model': 'robust_phase_conditioned_gaussian_approximation',
            'guaranteed_false_alarm_control': False,
            'tests_including_batch_correction': tests,
            'background_tail_fraction_abs_z_gt_3': diagnostic_tail,
            'null_warning': 'heavy_tails_or_abundant_anomalies' if diagnostic_tail > .02 else None,
            'noise_floor': noise_floor, 'scales_canonical_pixels': list(scales)}


def cell_descriptors(features: np.ndarray, anchor_shape=(3, 6)) -> np.ndarray:
    """Multiscale Lab/texture statistics, with a stable phase slot per anchor."""
    n, h, w, _ = features.shape
    result = []
    for row in range(anchor_shape[0]):
        for col in range(anchor_shape[1]):
            cy, cx = (row + .5) * h / anchor_shape[0], (col + .5) * w / anchor_shape[1]
            levels = []
            for scale in (1., 2., 3.):
                ry, rx = max(2, round(h / anchor_shape[0] * scale / 2)), max(2, round(w / anchor_shape[1] * scale / 2))
                y0, y1 = max(0, int(cy - ry)), min(h, int(cy + ry))
                x0, x1 = max(0, int(cx - rx)), min(w, int(cx + rx))
                region = features[:, y0:y1, x0:x1]
                levels.extend([region.mean(axis=(1, 2)), region.std(axis=(1, 2)),
                               np.abs(np.diff(region, axis=1)).mean(axis=(1, 2)),
                               np.abs(np.diff(region, axis=2)).mean(axis=(1, 2))])
            result.append(np.concatenate(levels, axis=1))
    return np.stack(result, axis=1).astype(np.float32)


def analyze_image(image: np.ndarray, batch_size: int = 1, lattice: dict | None = None) -> dict:
    lattice = lattice or recover_lattice(image)
    if not lattice['reliable']:
        return {'lattice': lattice, 'status': 'geometry_uncertain'}
    pack = pack_cells(image, lattice)
    fca = rank_correspondence_map(pack['features'])
    significance = residual_significance(pack['features'], pack['valid'], batch_size=batch_size)
    fca_image, coverage = unpack_cells(fca, pack)
    z_image, _ = unpack_cells(significance['z'], pack)
    # Interpolate z and recompute the tail; do not average logarithmic tail probabilities.
    tests = significance['tests_including_batch_correction']
    log_nfa = (math.log(max(1, tests)) + math.log(2) + special.log_ndtr(-z_image)) / math.log(10)
    log_nfa[~coverage] = math.inf
    reference = np.median(pack['cells'], axis=0).astype(np.float32)
    reference_image, _ = unpack_cells(np.broadcast_to(reference, pack['cells'].shape), pack)
    return {'lattice': lattice, 'status': 'analyzed', 'pack': pack,
            'fca': fca_image, 'z': z_image, 'log10_nfa': log_nfa.astype(np.float32),
            'coverage': coverage, 'reference_image': np.uint8(np.clip(reference_image, 0, 255)),
            'descriptors': cell_descriptors(pack['features']),
            'statistics': {key: value for key, value in significance.items()
                           if key not in ('z', 'log10_nfa', 'scale_index')}}


def mutual_scores(descriptors: list[np.ndarray], groups: list[str], reference_limit: int = 24,
                  fraction: float = .3) -> list[dict]:
    """Batch-conditioned handcrafted scoring, one source per excluded-source group.

    Matching is within the same canonical phase slot. Distinct-score percentiles
    are descriptive only, not anomaly probabilities or a calibrated test.
    """
    from scipy.spatial import cKDTree
    if len(descriptors) != len(groups) or not descriptors:
        raise ValueError('A descriptor array and a source group are required per image')
    representatives_by_group = {}
    for index, group in enumerate(groups):
        digest = hashlib.sha256(descriptors[index].tobytes()).hexdigest()
        previous = representatives_by_group.get(group)
        if previous is None or digest < previous[0]:
            representatives_by_group[group] = (digest, index)
    balanced_indices = [value[1] for _, value in sorted(representatives_by_group.items())]
    all_values = np.concatenate([descriptors[i].reshape(-1, descriptors[i].shape[-1]) for i in balanced_indices])
    center = np.median(all_values, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(all_values - center), axis=0), .01)
    normalized = [(d - center) / spread for d in descriptors]
    # Deterministic low-dimensional embedding; fitted to an unlabeled batch only.
    sample = ((all_values[::max(1, len(all_values) // 20000)] - center) / spread).astype(np.float64)
    _, singular, vh = np.linalg.svd(sample - sample.mean(axis=0), full_matrices=False)
    energy = max(float((singular ** 2).sum()), 1e-12)
    dimensions = min(12, len(vh), int(np.searchsorted(np.cumsum(singular ** 2) / energy, .98)) + 1)
    projection = vh[:dimensions].T.astype(np.float32)
    reduced = [d @ projection for d in normalized]
    trees = [[cKDTree(d[:, slot, :]) for slot in range(d.shape[1])] for d in reduced]
    results = []
    for i, target in enumerate(reduced):
        # Group representatives and scaling are invariant to exact duplicates.
        representatives = [j for j in balanced_indices if groups[j] != groups[i]]
        representatives.sort()
        if len(representatives) > reference_limit:
            pick = np.linspace(0, len(representatives) - 1, reference_limit).round().astype(int)
            representatives = [representatives[p] for p in pick]
        if len(representatives) < 3:
            results.append({'status': 'insufficient_independent_visual_groups', 'reference_indices': representatives,
                            'score': None, 'projection_dimensions': dimensions})
            continue
        distances = []
        for j in representatives:
            local = np.stack([trees[j][slot].query(target[:, slot], k=1)[0]
                              for slot in range(target.shape[1])], axis=1)
            distances.append(local / math.sqrt(dimensions))
        distances = np.sort(np.asarray(distances, np.float32), axis=0)
        k = max(1, math.ceil(len(distances) * fraction))
        scores = distances[:k].mean(axis=0)
        results.append({'status': 'available', 'reference_indices': representatives,
                        'score': scores, 'projection_dimensions': dimensions,
                        'bottom_fraction': fraction, 'averaged_reference_count': k,
                        'implementation': 'handcrafted_phase_conditioned_mutual_scoring_not_official_MuSc'})
    return results


def score_anchor_raster(scores: np.ndarray, pack: dict, anchor_shape=(3, 6)) -> np.ndarray:
    w, h = pack['canonical_size']
    maps = np.asarray([cv2.resize(s.reshape(anchor_shape), (w, h), interpolation=cv2.INTER_LINEAR)
                       for s in scores], np.float32)
    return unpack_cells(maps, pack)[0]


def candidate_regions(mask: np.ndarray, z: np.ndarray, fca: np.ndarray,
                      lattice: dict, min_area: int = 6) -> tuple[np.ndarray, list[dict]]:
    """Group thresholded evidence without adding untested pixels to the mask."""
    binary = np.uint8(mask)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    filtered = np.zeros_like(binary)
    regions = []
    xs, ys = lattice['x']['positions'], lattice['y']['positions']
    for label in range(1, count):
        x, y, w, h, area = map(int, stats[label])
        if area < min_area:
            continue
        selected = labels[y:y+h, x:x+w] == label
        filtered[y:y+h, x:x+w][selected] = 255
        cx, cy = map(float, centroids[label])
        dx = min(abs(cx - value) for value in xs) / lattice['x']['period']
        dy = min(abs(cy - value) for value in ys) / lattice['y']['period']
        structure = 'separator_neighborhood' if min(dx, dy) < .055 else 'cell_interior'
        regions.append({'box_rectified_xywh': [x, y, w, h], 'area_pixels': area,
                        'centroid_rectified': [cx, cy], 'structure': structure,
                        'max_residual_z': float(z[y:y+h, x:x+w][selected].max()),
                        'mean_rank_correspondence_error': float(fca[y:y+h, x:x+w][selected].mean()),
                        'semantic_class': 'unclassified_visible_anomaly_candidate'})
    regions.sort(key=lambda r: r['max_residual_z'], reverse=True)
    return filtered, regions


def image_fingerprint(image: np.ndarray, lattice: dict) -> np.ndarray:
    canonical = np.ascontiguousarray(np.rot90(image, lattice['rotation_quarters']))
    small = cv2.resize(canonical, (192, 288), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    residual = gray - cv2.GaussianBlur(gray, (0, 0), 3.)
    blurred = cv2.GaussianBlur(residual, (0, 0), 1.)
    tiny = cv2.resize(blurred, (24, 36), interpolation=cv2.INTER_AREA).ravel()
    tiny /= max(float(np.linalg.norm(tiny)), 1e-6)
    return tiny


def prepare_overlap_features(image, lattice):
    q = lattice['rotation_quarters']
    canonical = np.ascontiguousarray(np.rot90(image, q))
    height, width = canonical.shape[:2]
    size = (600, 900)
    small = cv2.resize(canonical, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # Suppress the most repetitive bright lines, retain irregular surface detail.
    white = cv2.inRange(small, (150, 150, 150), (255, 255, 255))
    white = cv2.dilate(white, np.ones((3, 3), np.uint8))
    mask = 255 - white
    mask[:10] = mask[-10:] = 0
    mask[:, :10] = mask[:, -10:] = 0
    sift = cv2.SIFT_create(nfeatures=1400, contrastThreshold=.012, edgeThreshold=12)
    points, descriptors = sift.detectAndCompute(gray, mask)
    width_native, height_native = image.shape[1], image.shape[0]
    orientations = [np.eye(3),
                    np.array([[0,1,0],[-1,0,width_native-1],[0,0,1]],float),
                    np.array([[-1,0,width_native-1],[0,-1,height_native-1],[0,0,1]],float),
                    np.array([[0,-1,height_native-1],[1,0,0],[0,0,1]],float)]
    orientation = orientations[q]
    scaling = np.diag([size[0]/width, size[1]/height, 1.])
    return points, descriptors, scaling @ orientation

def pair_overlap(image_a: np.ndarray | None, image_b: np.ndarray | None, lattice_a: dict, lattice_b: dict,
                 prepared_a=None, prepared_b=None) -> dict:
    """Conservative SIFT overlap with lattice-alias and coverage checks.

    Returns a visual correspondence, never a confirmed physical identity.
    Homography maps native rectified B coordinates to native rectified A.
    """
    ka, da, ta = prepared_a if prepared_a is not None else prepare_overlap_features(image_a, lattice_a)
    kb, db, tb = prepared_b if prepared_b is not None else prepare_overlap_features(image_b, lattice_b)
    if da is None or db is None or min(len(da), len(db)) < 30:
        return {'supported': False, 'reason': 'insufficient_irregular_surface_features'}
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(db, da, k=2)
    reverse = matcher.knnMatch(da, db, k=2)
    reverse_best = {m.queryIdx: m.trainIdx for m, n in reverse if m.distance < .7*n.distance}
    good = [m for m, n in forward if m.distance < .7*n.distance and reverse_best.get(m.trainIdx) == m.queryIdx]
    if len(good) < 24:
        return {'supported': False, 'reason': 'too_few_distinctive_mutual_matches', 'mutual_matches': len(good)}
    src = np.float32([kb[m.queryIdx].pt for m in good])
    dst = np.float32([ka[m.trainIdx].pt for m in good])
    homography, flags = cv2.findHomography(src, dst, cv2.RANSAC, 2.0, maxIters=3000, confidence=.999)
    if homography is None:
        return {'supported': False, 'reason': 'homography_failed'}
    inliers = flags.ravel().astype(bool)
    count = int(inliers.sum())
    coverage = cv2.contourArea(cv2.convexHull(src[inliers])) / (600*900) if count >= 3 else 0
    projected = cv2.perspectiveTransform(src[None], homography)[0]
    error = float(np.median(np.linalg.norm(projected[inliers]-dst[inliers],axis=1))) if count else math.inf
    corners = np.float32([[0,0],[599,0],[599,899],[0,899]])
    warped = cv2.perspectiveTransform(corners[None],homography)[0]
    # Accept only identity or half-turn plus small crop/rectification variation.
    identity_drift = np.max(np.linalg.norm(warped-corners,axis=1))
    half_turn_drift = np.max(np.linalg.norm(warped-corners[[2,3,0,1]],axis=1))
    grid = lattice_a['y'] if lattice_a['rotation_quarters'] % 2 else lattice_a['x']
    shortest_cell = min(600/max(3, grid['count']), 900/max(lattice_a['x']['count'],lattice_a['y']['count']))
    supported = bool(count >= 24 and count/len(good) >= .55 and coverage >= .28 and error <= 1.2
                     and min(identity_drift,half_turn_drift) < .32*shortest_cell)
    native = np.linalg.inv(ta) @ homography @ tb
    native /= native[2,2]
    return {'supported': supported, 'reason': None if supported else 'weak_spatial_support_or_periodic_alias',
            'mutual_matches': len(good), 'inliers': count, 'coverage_fraction': coverage,
            'median_reprojection_error_preview_px': error,
            'corner_drift_preview_px': float(min(identity_drift,half_turn_drift)),
            'homography_b_to_a': native.tolist() if supported else None,
            'identity_status': 'visual_overlap_candidate_not_confirmed_physical_identity'}
