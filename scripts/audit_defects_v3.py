#!/usr/bin/env python3
"""Audit a completed V3 export without rerunning detection or claiming accuracy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from surface_core import pack_cells, unpack_cells


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct_reference_count(record, settings):
    """Rebuild float32 validity raster from saved donor transforms, without fitting.

    Exported diagnostic maps use float16; thresholding rounded counts at five
    can differ from the original float32 mask. Verify the threshold against the
    saved geometry and donor validity, not against rounded diagnostics.
    """
    image = cv2.imread(record['input_path'])
    config = settings['config']
    pack = pack_cells(image, record['lattice'], config['width'], config['height'])
    count = np.zeros(pack['valid'].shape, np.float32)
    for registration in record['registration']:
        i = registration['cell_index']
        for donor in registration['donors']:
            if not donor['accepted']:
                continue
            j = donor['cell_index']
            if donor['acceptance_kind'] == 'identity_already_aligned':
                donor_valid = pack['valid'][j] > 0
            else:
                donor_valid = cv2.warpAffine(pack['valid'][j], np.asarray(donor['sampling_transform'], np.float32),
                    (config['width'], config['height']), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT) > 0
            count[i] += (pack['valid'][i] > 0) & donor_valid
    return unpack_cells(count, pack)


def main():
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('outputs/defect_detection_v3'))
    args = p.parse_args()
    root = args.output
    summary = json.loads((root / 'summary.json').read_text())
    settings = json.loads((root / 'settings.json').read_text())
    records = [json.loads(path.read_text()) for path in sorted((root / 'metadata').glob('*.json'))]
    errors = []
    checks = 0

    def check(condition, message):
        nonlocal checks
        checks += 1
        if not condition:
            errors.append(message)

    check(len(records) == summary['image_count'] == settings['image_count'], 'Metadata/image count mismatch')
    input_paths = sorted(Path(settings['input']).glob('*.jpg'))
    check(len(input_paths) == len(records), 'Input set count mismatch')
    for name, digest in settings['source_code_sha256'].items():
        check(sha256(Path(__file__).parent / name) == digest, f'Source hash changed: {name}')
    check(not list(root.rglob('*.html')), 'HTML file unexpectedly generated')
    check(summary['html_generated'] is False, 'HTML flag mismatch')
    with (root / 'detections.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    valid = [r for r in records if r['status'] == 'analyzed']
    count = sum(r['defect_count'] for r in valid)
    check(count == len(rows) == summary['local_candidate_count'], 'Candidate/CSV/summary count mismatch')
    check(len(valid) == summary['analyzed_count'], 'Analyzed count mismatch')
    row_counts = {}
    for row in rows:
        row_counts[row['image']] = row_counts.get(row['image'], 0) + 1
    sources = {}
    source_photo_checks = 0
    for path in sorted((Path(settings['input']).parent / 'metadata').glob('*.json')):
        source = json.loads(path.read_text())
        if source.get('source_sha256'):
            check(sha256(Path(source['source_path'])) == source['source_sha256'], f'Original photo changed: {path.name}')
            source_photo_checks += 1
        for panel in source.get('panels', []):
            sources[Path(panel['file']).stem] = np.asarray(panel['homography_source_to_output'], np.float64)
    candidate_pixels = observed_pixels = inferred_pixels = unassessed_pixels = 0
    coverage_pixels = 0
    coordinate_checks = 0
    max_coordinate_error = 0.
    observed_stability_evaluated_sum = 0.
    half_precision_threshold_ambiguities = 0
    prior_count = downgraded = 0
    for record in records:
        name = record['id']
        check(sha256(Path(record['input_path'])) == record['input_sha256'], f'Input changed: {name}')
        with Image.open(record['input_path']) as image:
            w, h = image.size
        for folder in ('overlays', 'comparisons'):
            path = root / folder / f'{name}.jpg'
            check(path.is_file(), f'Missing {path}')
            if path.exists():
                with Image.open(path) as image:
                    expected = (w * 3, h + 54) if folder == 'comparisons' else (w, h)
                    check(image.size == expected, f'JPG size mismatch: {path}')
        if record['status'] != 'analyzed':
            continue
        for folder in ('review_overlays', 'references'):
            path = root / folder / f'{name}.jpg'
            check(path.is_file(), f'Missing {path}')
            if path.exists():
                with Image.open(path) as image:
                    check(image.size == (w, h), f'JPG size mismatch: {path}')
        masks = {}
        for folder in ('masks', 'review_masks', 'unassessed_masks', 'inferred_masks'):
            path = root / folder / f'{name}.png'
            pixels = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            check(pixels is not None and pixels.shape == (h, w), f'Mask missing/size mismatch: {path}')
            if pixels is None:
                raise ValueError(str(path))
            masks[folder] = pixels > 0
        accepted = masks['masks']
        inferred = masks['inferred_masks']
        direct = accepted & ~inferred
        exact_refcount, exact_coverage = reconstruct_reference_count(record, settings)
        with np.load(root / 'maps' / f'{name}.npz') as data:
            check(all(np.isfinite(data[key]).all() for key in data.files), f'Nonfinite evidence: {name}')
            coverage = data['coverage']
            stored_refcount = data['reference_count']
            check(np.array_equal(stored_refcount, exact_refcount.astype(np.float16)), f'Reference validity reconstruction mismatch: {name}')
            check(np.array_equal(coverage, exact_coverage), f'Coverage reconstruction mismatch: {name}')
            refcount = exact_refcount
            check(np.all(~accepted | coverage), f'Candidate outside coverage: {name}')
            check(np.all(~inferred | accepted), f'Inference outside candidate: {name}')
            check(np.array_equal(direct, data['observed_evidence']), f'Observed/inferred separation failed: {name}')
            check(np.all(refcount[direct] >= settings['config']['minimum_donors']), f'Direct support lacks references: {name}')
            unassessed = coverage & (refcount < settings['config']['minimum_donors'])
            rounded_unassessed = coverage & (stored_refcount < settings['config']['minimum_donors'])
            half_precision_threshold_ambiguities += int((unassessed != rounded_unassessed).sum())
            check(np.array_equal(unassessed, masks['unassessed_masks']), f'Unassessed mask mismatch: {name}')
            fraction = float((coverage & ~unassessed).sum() / max(1, coverage.sum()))
            check(abs(fraction - record['eligible_fraction_of_coverage']) < 1e-10, f'Eligibility mismatch: {name}')
            observed_stability_evaluated_sum += float(data['stability_evaluated'][direct].astype(np.float64).sum())
            coverage_pixels += int(coverage.sum())
            unassessed_pixels += int(unassessed.sum())
        check(row_counts.get(name, 0) == len(record['detections']) == record['defect_count'], f'Per-image CSV count mismatch: {name}')
        scores = [d['ranking_score'] for d in record['detections']]
        check(scores == sorted(scores, reverse=True), f'Candidate sorting mismatch: {name}')
        for d in record['detections']:
            check(d['inferred_pixels_used_for_scoring'] is False, f'Inferred pixels affect confidence: {name}')
            check(d['minimum_valid_reference_count'] >= settings['config']['minimum_donors'], f'Region lacks references: {name}')
            check(not d['review_reasons'], f'Accepted region has review reasons: {name}')
            if 'comparison_crop' in d:
                check((root / d['comparison_crop']).is_file(), f'Missing crop: {name}/{d["id"]}')
        for d in record['detections'][:3]:
            matrix = sources.get(name)
            polygon = d.get('polygon_oriented_source')
            check(matrix is not None and polygon is not None, f'Source mapping missing: {name}')
            if matrix is not None and polygon is not None:
                projected = cv2.perspectiveTransform(np.asarray(polygon, np.float64)[None], matrix)[0]
                x, y, bw, bh = d['box_rectified_xywh']
                expected = np.asarray([[x, y], [x+bw-1, y], [x+bw-1, y+bh-1], [x, y+bh-1]])
                error = float(np.max(np.abs(projected - expected)))
                max_coordinate_error = max(max_coordinate_error, error)
                coordinate_checks += 1
                check(error < .001, f'Source coordinate roundtrip error: {name}: {error}')
        group_by_cell = {i: mode for mode, indices in record['mode_info']['groups'].items() for i in indices}
        for registration in record['registration']:
            i = registration['cell_index']
            donors = registration['donors']
            check(len(donors) <= settings['config']['donors'], f'Too many donors: {name}/{i}')
            check(len(set(d['cell_index'] for d in donors)) == len(donors), f'Duplicate donors: {name}/{i}')
            check(sum(d['accepted'] for d in donors) == registration['accepted_reference_count'], f'Donor count mismatch: {name}/{i}')
            for donor in donors:
                j = donor['cell_index']
                check(j != i and group_by_cell.get(j) == group_by_cell.get(i), f'Self/foreign-mode donor: {name}/{i}/{j}')
        for item in record['previous_attribution']:
            prior_count += 1
            downgraded += item['status'] == 'downgraded_for_review'
            check(item['ground_truth_false_positive_verified'] is False, f'Unverified false positive reported as truth: {name}')
        candidate_pixels += int(accepted.sum())
        observed_pixels += int(direct.sum())
        inferred_pixels += int(inferred.sum())
        check(int(direct.sum()) == record['observed_candidate_pixels'], f'Observed pixel count mismatch: {name}')
        check(int(inferred.sum()) == record['inferred_gap_pixels'], f'Inferred pixel count mismatch: {name}')
    check(prior_count == summary['previous_candidates_spatially_compared'], 'Previous attribution count mismatch')
    check(downgraded == summary['previous_candidates_downgraded_for_review'], 'Downgraded count mismatch')
    check(observed_pixels == summary['observed_candidate_pixels'], 'Observed summary count mismatch')
    check(inferred_pixels == summary['inferred_gap_pixels'], 'Inferred summary count mismatch')
    check(abs(np.mean([r['eligible_fraction_of_coverage'] for r in valid]) - summary['mean_eligible_fraction_of_coverage']) < 1e-10, 'Eligibility summary mismatch')
    report = {'passed': not errors, 'checks': checks, 'errors': errors,
              'image_count': len(records), 'analyzed_count': len(valid), 'candidate_count': count,
              'original_photo_hashes_checked': source_photo_checks,
              'source_coordinate_roundtrip_regions_checked': coordinate_checks,
              'maximum_coordinate_roundtrip_error_pixels': max_coordinate_error,
              'observed_candidate_pixels': observed_pixels, 'inferred_gap_pixels': inferred_pixels,
              'candidate_pixels': candidate_pixels, 'coverage_pixels': coverage_pixels,
              'unassessed_pixels': unassessed_pixels,
              'area_weighted_eligible_fraction_of_coverage': 1 - unassessed_pixels / max(1, coverage_pixels),
              'mean_conditional_probe_evaluation_weight_in_observed_candidates': observed_stability_evaluated_sum / max(1, observed_pixels),
              'float16_reference_count_threshold_ambiguity_pixels': half_precision_threshold_ambiguities,
              'reference_eligibility_checked_using': 'float32_reconstruction_from_saved_donor_sampling_and_validity',
              'html_files_found': len(list(root.rglob('*.html'))),
              'accuracy_measured': False}
    (root / 'artifact_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
