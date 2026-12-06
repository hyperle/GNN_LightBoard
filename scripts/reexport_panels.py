#!/usr/bin/env python3
"""Re-export existing panel corners from original photos at an explicit display size."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from extract_panels import read_image, resize_image, save_jpeg


def reexport(input_run: Path, output: Path, width: int, height: int):
    input_run, output = input_run.resolve(), output.resolve()
    if min(width, height) < 128 or max(width, height) > 16384:
        raise ValueError('Output dimensions must be between 128 and 16384 pixels')
    if output == input_run or output.is_relative_to(input_run):
        raise ValueError('Choose a separate output directory')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory is nonempty; choose a new directory')
    paths = sorted((input_run / 'metadata').glob('*.json'))
    if not paths:
        raise ValueError('No source metadata found')
    records = [json.loads(path.read_text(encoding='utf-8')) for path in paths]
    if any(record.get('error') or not record.get('panels') for record in records):
        raise ValueError('Input run contains failed or empty records')
    sources = {Path(record['source_path']).resolve() for record in records}
    for source in sources:
        if output == source.parent or output.is_relative_to(source.parent):
            raise ValueError('Output must be outside the original photo directory')
        if not source.is_file():
            raise ValueError(f'Original photo is missing: {source.name}')
    for directory in ('panels', 'metadata', 'thumbnails'):
        (output / directory).mkdir(parents=True, exist_ok=True)
    destination = np.float32([[0, 0], [width - 1, 0],
                              [width - 1, height - 1], [0, height - 1]])
    settings = {'operation': 'rerender_existing_corners_from_originals',
                'input_run': str(input_run), 'output_size': [width, height],
                'display_aspect_ratio': width / height,
                'orientation': 'preserve_previous_export_corner_order',
                'pixel_sampling': 'single_perspective_warp_from_oriented_original'}
    (output / 'settings.json').write_text(json.dumps(settings, indent=2), encoding='utf-8')
    start = time.monotonic()
    exported = []
    panel_count = 0
    for index, original_record in enumerate(records, 1):
        record = copy.deepcopy(original_record)
        source = Path(record['source_path'])
        with source.open('rb') as stream:
            source_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
        if source_hash != record['source_sha256']:
            raise ValueError(f'Source hash changed: {source.name}')
        image = read_image(source)
        if [image.shape[1], image.shape[0]] != record['source_size']:
            raise ValueError(f'Oriented dimensions changed: {source.name}')
        record.pop('overlay', None)
        record.update({'aspect_ratio_mode': 'fixed_display',
                       'aspect_ratio_width_over_height': width / height,
                       'aspect_ratio_assumed': False,
                       'ratio_is_physical_measurement': False,
                       'reexported_from_metadata': str(input_run / 'metadata' / (record['id'] + '.json'))})
        for panel in record['panels']:
            corners = np.float32(panel['corners_source'])
            if corners.shape != (4, 2) or not np.isfinite(corners).all():
                raise ValueError(f'Invalid source corners: {source.name}')
            # Keep the existing output corner order, including any prior rotation.
            matrix = cv2.getPerspectiveTransform(corners, destination)
            crop = cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LINEAR)
            filename = Path(panel['file']).name
            save_jpeg(output / 'panels' / filename, crop, quality=96)
            save_jpeg(output / 'thumbnails' / filename, resize_image(crop, 450), quality=88)
            panel['previous_ratio_estimation'] = panel['ratio_estimation']
            panel['ratio_estimation'] = {'method': 'user_requested_display_ratio',
                                         'width_over_height': width / height,
                                         'physically_measured': False}
            panel.update({'file': 'panels/' + filename, 'output_size': [width, height],
                          'output_aspect_ratio': width / height,
                          'homography_source_to_output': matrix.tolist(),
                          'extraction_corners_changed': False})
            mapped = cv2.perspectiveTransform(corners[None], matrix)[0]
            if float(np.max(np.abs(mapped - destination))) > .01:
                raise ValueError(f'Corner mapping failed: {source.name}')
            panel_count += 1
        (output / 'metadata' / (record['id'] + '.json')).write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
        exported.append(record)
        if index % 25 == 0 or index == len(records):
            print(f'[{index}/{len(records)}] exported {panel_count} photos at {width}x{height}', flush=True)
    summary = {'created_utc': datetime.now(timezone.utc).isoformat(),
               'operation': settings['operation'], 'input_run': str(input_run),
               'image_count': len(records), 'panel_count': panel_count,
               'images_with_panels': len(exported), 'missing_sources': [], 'error_count': 0,
               'output_size': [width, height], 'display_aspect_ratio_width_over_height': width / height,
               'ratio_is_physical_measurement': False, 'source_corners_preserved': True,
               'source_hashes_verified': len(exported), 'elapsed_seconds': round(time.monotonic() - start, 2)}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    with (output / 'manifest.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=('source', 'photo', 'width', 'height', 'metadata'))
        writer.writeheader()
        for record in exported:
            for panel in record['panels']:
                writer.writerow({'source': record['source_name'], 'photo': panel['file'],
                                 'width': width, 'height': height,
                                 'metadata': 'metadata/' + record['id'] + '.json'})
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=1500)
    parser.add_argument('--height', type=int, default=1000)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    reexport(args.input_run, args.output, args.width, args.height)


if __name__ == '__main__':
    main()
