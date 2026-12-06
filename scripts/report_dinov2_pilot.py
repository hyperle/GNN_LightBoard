#!/usr/bin/env python3
"""Audit real DINOv2 pilot and compare rarity on the identical unlabeled pool.

The handcrafted control recomputes cross-image rarity only. It is not a second
full detector run, a labeled accuracy benchmark, or a physical defect diagnosis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from cross_image_features import CrossImageBank, build_entry
from surface_core import pack_cells


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text())


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f'Cannot read {path}')
    return image


def distribution(values):
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise ValueError('Non-finite cross-image score')
    if values.size == 0:
        return {'count': 0, 'minimum': None, 'median': None, 'p99': None, 'maximum': None}
    return dict(zip(('count', 'minimum', 'median', 'p99', 'maximum'),
                    (int(values.size), float(values.min()), float(np.median(values)),
                     float(np.quantile(values, .99)), float(values.max()))))


def heat_overlay(image, score, eligible):
    heat = cv2.applyColorMap(np.uint8(np.clip(score / 8, 0, 1) * 255), cv2.COLORMAP_TURBO)
    out = cv2.addWeighted(image, .45, heat, .55, 0)
    out[~eligible] = cv2.addWeighted(image, .6, np.full_like(image, 135), .4, 0)[~eligible]
    return out


def render(path, panels, footer):
    tile_w, tile_h, top, bottom = 750, 500, 46, 34
    canvas = np.full((tile_h + top + bottom, len(panels) * tile_w, 3), 28, np.uint8)
    for i, (title, pixels) in enumerate(panels):
        canvas[top:top+tile_h, i*tile_w:(i+1)*tile_w] = cv2.resize(pixels, (tile_w, tile_h))
        cv2.putText(canvas, title, (i*tile_w+10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, footer, (10, top+tile_h+23), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (245, 245, 245), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(str(path))


def run(args):
    cv2.setNumThreads(1)
    summary = load_json(args.pilot / 'summary.json')
    settings = load_json(args.pilot / 'settings.json')
    smoke = load_json(args.smoke / 'readiness.json')
    groups = load_json(args.pilot / 'reference_groups.json')
    ids = groups['ids']
    if not (summary['neural_features_executed'] and settings['backend'].startswith('frozen_dinov2')
            and smoke['neural_features_executed'] and smoke['pretrained_weights_loaded']):
        raise ValueError('Actual pretrained inference evidence is required')
    if settings['dino_weights_sha256'] != smoke['weights_sha256']:
        raise ValueError('Smoke test and pilot used different checkpoints')
    records = [load_json(args.pilot / 'metadata' / f'{name}.json') for name in ids]
    if len(records) != summary['image_count']:
        raise ValueError('Incomplete pilot')
    entries = [build_entry(Path(r['input_path']), r['lattice']) for r in records]
    control = CrossImageBank(entries)
    if not np.array_equal(control.groups, groups['groups']):
        raise ValueError('Control exclusion groups differ from neural pilot')
    code_unchanged = all(sha256(Path(__file__).parent/name) == digest
                         for name, digest in settings['code_sha256'].items())
    if not code_unchanged:
        raise ValueError('Detector source changed after pilot started')
    folder = args.pilot / 'backend_comparisons'
    folder.mkdir(exist_ok=True)
    checks = []
    norm_errors = []
    unit_entries = []
    with np.load(args.pilot / 'feature_cache.npz') as cache:
        for i in range(len(records)):
            features = cache[f'{i}_descriptors']
            if features.shape[-3:] != (4, 8, 768) or not np.isfinite(features).all():
                raise ValueError('Invalid DINOv2 cached descriptors')
            norm_errors.append(float(np.abs(np.linalg.norm(features, axis=-1)-1).max()))
            unit_entries.append({
                'id': ids[i],
                # RMS(sqrt(D)*delta) == L2(delta): change distance units only.
                'descriptors': features.astype(np.float32)*np.float32(np.sqrt(768)),
                'profile': cache[f'{i}_profile'].copy(),
                'signature': cache[f'{i}_signature'].copy(),
            })
    unit_bank = CrossImageBank(unit_entries, backend='frozen_dinov2_vits14_l2_units_diagnostic_only')
    unit_folder = args.pilot/'distance_unit_diagnostic_maps'
    unit_folder.mkdir(exist_ok=True)
    for i, r in enumerate(records):
        name = r['id']
        image = read_image(Path(r['input_path']))
        pack = pack_cells(image, r['lattice'], 192, 72)
        cross = control.score(i, pack)
        unit_cross = unit_bank.score(i, pack)
        if cross['reference_image_ids'] != r['cross_image']['reference_image_ids']:
            raise ValueError(f'Control donor pool differs: {name}')
        with np.load(args.pilot / 'maps' / f'{name}.npz') as maps:
            dino_score = maps['cross_score'].astype(np.float32)
            dino_raw = maps['cross_raw_distance'].astype(np.float32)
            dino_eligible = maps['cross_eligible']
            coverage = maps['coverage']
            local_score = maps['local_score'].astype(np.float32)
            local_stability = maps['local_stability'].astype(np.float32)
            # Storage is float16 for these neural maps; distributions are approximate.
            neural_distribution = distribution(dino_score[dino_eligible])
            control_distribution = distribution(cross['score'][cross['eligible']])
        if not np.array_equal(unit_cross['eligible'], dino_eligible):
            raise ValueError(f'Distance unit ablation changed reference eligibility: {name}')
        if unit_cross['reference_image_ids'] != r['cross_image']['reference_image_ids']:
            raise ValueError(f'Distance unit ablation changed reference pool: {name}')
        unit_seed = (unit_cross['score'] >= 3.5) & unit_cross['eligible']
        unit_local_support = unit_seed & (local_score >= 4.5) & (local_stability >= .65)
        np.savez_compressed(unit_folder/f'{name}.npz',
                            score=unit_cross['score'].astype(np.float32),
                            raw_distance=unit_cross['raw_distance'].astype(np.float32),
                            eligible=unit_cross['eligible'], seed_pixels=unit_seed,
                            local_cosupport_pixels=unit_local_support)
        mask = read_image(args.pilot / 'masks' / f'{name}.png', cv2.IMREAD_GRAYSCALE) > 0
        strict = read_image(args.pilot / 'adaptive_masks' / f'{name}.png', cv2.IMREAD_GRAYSCALE) > 0
        old_strict = read_image(args.v4 / 'adaptive_masks' / f'{name}.png', cv2.IMREAD_GRAYSCALE) > 0
        count, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask), 8)
        actual_boxes = sorted(stats[1:, :4].tolist())
        recorded_boxes = sorted(d['box_rectified_xywh'] for d in r['detections'])
        if count-1 != r['defect_count'] or actual_boxes != recorded_boxes:
            raise ValueError(f'Alarm components or boxes do not match mask: {name}')
        if int(mask.sum()) != r['candidate_pixels']:
            raise ValueError(f'Alarm pixel count does not match metadata: {name}')
        if np.any(strict & ~mask):
            raise ValueError(f'Inherited strict detections were lost: {name}')
        check = {
            'id': name,
            'input_hash_unchanged': sha256(Path(r['input_path'])) == r['input_sha256'],
            'alarm_components_boxes_and_pixel_counts_match': True,
            'strict_mask_equal_to_previous_v4': bool(np.array_equal(strict, old_strict)),
            'inherited_strict_pixels_lost': int((strict & ~mask).sum()),
            'additional_alarm_pixels_over_strict': int((mask & ~strict).sum()),
            'candidate_count': r['defect_count'],
            'neural_supported_component_count': sum(d['decision'] == 'local_and_cross_image_supported' for d in r['detections']),
            'high_priority_review_count': r['high_priority_review_count'],
            'cross_eligibility_equal_between_backends': bool(np.array_equal(cross['eligible'], dino_eligible)),
            'neural_cross_eligible_fraction': float(dino_eligible[coverage].mean()),
            'handcrafted_cross_eligible_fraction': float(cross['eligible'][coverage].mean()),
            'neural_score_approximate_float16': neural_distribution,
            'handcrafted_score_float32': control_distribution,
            'neural_raw_rms_distance_approximate_float16': distribution(dino_raw[dino_eligible]),
            'neural_seed_pixels': int(((dino_score >= 3.5) & dino_eligible).sum()),
            'handcrafted_seed_pixels': int(((cross['score'] >= 3.5) & cross['eligible']).sum()),
            'distance_unit_diagnostic_score': distribution(unit_cross['score'][unit_cross['eligible']]),
            'distance_unit_diagnostic_seed_pixels': int(unit_seed.sum()),
            'distance_unit_diagnostic_local_cosupport_pixels_not_alarms': int(unit_local_support.sum()),
        }
        checks.append(check)
        render(folder / f'{name}.jpg', [
            ('ORIGINAL', image),
            ('HANDCRAFTED: SAME 12-IMAGE POOL', heat_overlay(image, cross['score'], cross['eligible'])),
            ('DINOv2: CURRENT RMS DISTANCE', heat_overlay(image, dino_score, dino_eligible)),
            ('DINOv2: L2-UNIT DIAGNOSTIC ONLY', heat_overlay(image, unit_cross['score'], unit_cross['eligible'])),
            (f'DINOv2 FUSED: {r["defect_count"]} CANDIDATES', read_image(args.pilot/'overlays'/f'{name}.jpg')),
            ('DINOv2 REVIEW / UNKNOWN', read_image(args.pilot/'review_overlays'/f'{name}.jpg')),
        ], f'{name}; heat scores 0..8; gray=unassessed; not accuracy / not a physical defect classification')
        print(f'[matched control {i+1}/{len(records)}] {name}', flush=True)
    positions = np.linspace(0, len(ids)-1, min(6, len(ids))).round().astype(int)
    sheet = Image.new('RGB', (2000, len(positions)*345+55), '#15202b')
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 12), 'ORIGINAL / HANDCRAFTED / DINO RMS / DINO L2 DIAGNOSTIC / ACTUAL FUSED / REVIEW; same reference pool', fill='white')
    for row, index in enumerate(positions):
        with Image.open(folder / f'{ids[index]}.jpg') as image:
            preview = ImageOps.contain(image, (1988, 305))
            sheet.paste(preview, (6, 50+row*345))
        draw.text((12, 50+row*345+310), ids[index], fill='white')
    sheet.save(args.pilot/'backend_comparison_overview.jpg', quality=94)
    audit = {
        'status': 'actual_pretrained_pilot_audited_not_accuracy_evaluation',
        'image_count': len(records), 'pretrained_weights_sha256': settings['dino_weights_sha256'],
        'real_pretrained_inference_confirmed': True, 'detector_source_hashes_unchanged': code_unchanged,
        'all_input_hashes_unchanged': all(c['input_hash_unchanged'] for c in checks),
        'all_alarm_components_boxes_and_pixel_counts_match': True,
        'all_strict_masks_equal_to_previous_v4': all(c['strict_mask_equal_to_previous_v4'] for c in checks),
        'additional_alarm_pixels_over_strict': sum(c['additional_alarm_pixels_over_strict'] for c in checks),
        'neural_supported_component_count': sum(c['neural_supported_component_count'] for c in checks),
        'high_priority_review_count': sum(c['high_priority_review_count'] for c in checks),
        'all_cross_eligibility_equal_between_backends': all(c['cross_eligibility_equal_between_backends'] for c in checks),
        'maximum_descriptor_unit_norm_error': max(norm_errors),
        'neural_seed_pixels': sum(c['neural_seed_pixels'] for c in checks),
        'handcrafted_same_pool_seed_pixels': sum(c['handcrafted_seed_pixels'] for c in checks),
        'control_scope': 'cross-image rarity recomputed on identical image pool, donors and exclusion groups; full handcrafted detector not rerun',
        'neural_maps_storage': 'float16; displayed distributions approximate',
        'candidate_count': summary['candidate_count'],
        'normalization_diagnostic': {
            'descriptor_dimension': 768,
            'descriptors_unit_l2_normalized': True,
            'distance_metric': 'root mean square of descriptor difference',
            'rms_to_l2_distance_factor': float(np.sqrt(768)),
            'current_rms_normalization_scale_floor': .01,
            'equivalent_l2_scale_floor': float(.01*np.sqrt(768)),
            'distance_unit_ablation_scope': 'identical cached frozen features, donors, eligibility, order statistic and score thresholds; RMS distance converted to L2 before robust normalization; diagnostic only, main detector outputs unchanged',
            'distance_unit_diagnostic_seed_pixels_not_alarms': sum(c['distance_unit_diagnostic_seed_pixels'] for c in checks),
            'distance_unit_diagnostic_local_cosupport_pixels_not_alarms': sum(c['distance_unit_diagnostic_local_cosupport_pixels_not_alarms'] for c in checks),
            'all_neural_scores_below_seed': all((c['neural_score_approximate_float16']['maximum'] or 0) < 3.5 for c in checks),
            'interpretation': 'RMS units coupled to a fixed scale floor suppress this pilot. L2-unit scores are a diagnostic, not confirmed detections or measured accuracy. No threshold has been tuned in this report.',
        },
        'labels_used': False, 'network_training': False, 'real_defect_accuracy_measured': False,
        'physical_classes_verified': False, 'html_generated': False, 'per_image': checks,
    }
    (args.pilot/'pilot_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in audit.items() if k != 'per_image'}, ensure_ascii=False, indent=2))
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('outputs/dinov2_pilot'))
    parser.add_argument('--v4', type=Path, default=Path('outputs/defect_detection_v4'))
    parser.add_argument('--smoke', type=Path, default=Path('outputs/dinov2_readiness'))
    run(parser.parse_args())
