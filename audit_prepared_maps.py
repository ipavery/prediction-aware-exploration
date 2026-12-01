#!/usr/bin/env python3
"""Audit prepared maps using the simulator's load transform and start selector.

Avoids importing the simulator, neural models, or compiled range_libc extension.
Writes start_positions_audit.csv and start_positions_audit.json beside manifest.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_cdt, label
from skimage.measure import block_reduce

from scripts.lama_pair_collection import select_start_positions


def audit_map(root, entry, count, buffer):
    path = root / entry['map_id']
    occupancy = np.load(path / 'occ_map.npy', allow_pickle=False)
    valid = np.load(path / 'valid_space.npy', allow_pickle=False)
    # Exact get_kth_occ_validspace_map transform: 1=occupied/2=free,
    # conservative min downsampling, mask max downsampling, 500px free padding.
    loaded = block_reduce(np.where(occupancy > 0, 2, 1).astype(np.uint8),
                          block_size=(2, 2), func=np.min, cval=1)
    loaded = np.pad((loaded == 1).astype(np.uint8), 500, constant_values=0)
    valid = block_reduce((valid > 0).astype(np.uint8),
                         block_size=(2, 2), func=np.max, cval=0)
    valid = np.pad(valid, 500, constant_values=0)
    points = select_start_positions(loaded, valid, count=count, seed=17, buffer=buffer)
    valid_free = (loaded == 0) & (valid > 0)
    components, component_count = label(valid_free)
    safe = valid_free & (distance_transform_cdt(loaded == 0) > buffer)
    safe_component_ids = np.unique(components[safe])
    selected_components = sorted({int(components[row, col]) for row, col in points})
    if len({tuple(point) for point in points}) != len(points):
        raise ValueError('duplicate start positions')
    if not all(safe[row, col] for row, col in points):
        raise ValueError('start position fails safety check')
    return {
        'map_id': entry['map_id'], 'split': entry['split'],
        'loaded_height': loaded.shape[0], 'loaded_width': loaded.shape[1],
        'safe_start_candidates': int(np.count_nonzero(safe)),
        'valid_free_components': component_count,
        'components_with_safe_starts': len(safe_component_ids),
        'selected_starts': len(points),
        'selected_components': len(selected_components),
        'start_positions_padded_row_col': json.dumps(points),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--maps-root', type=Path, required=True)
    parser.add_argument('--starts-per-map', type=int, default=4)
    parser.add_argument('--buffer', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args(argv)
    if args.starts_per_map < 1 or args.buffer < 0 or args.workers < 1:
        parser.error('starts/workers must be positive and buffer nonnegative')
    root = args.maps_root.resolve()
    with (root / 'manifest.csv').open(encoding='utf-8', newline='') as stream:
        entries = list(csv.DictReader(stream))
    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(audit_map, root, row, args.starts_per_map, args.buffer): row
                   for row in entries}
        for index, future in enumerate(as_completed(futures), 1):
            try:
                rows.append(future.result())
            except Exception as exc:
                errors.append({'map_id': futures[future]['map_id'], 'error': str(exc)})
            if index % 50 == 0 or index == len(entries):
                print(f'Audited {index}/{len(entries)} maps; {len(errors)} errors', flush=True)
    rows.sort(key=lambda row: row['map_id'])
    if rows:
        with (root / 'start_positions_audit.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        'prepared_maps': len(entries), 'audited_maps': len(rows),
        'split_counts': dict(Counter(row['split'] for row in rows)),
        'requested_starts_per_map': args.starts_per_map, 'start_buffer': args.buffer,
        'total_selected_starts': sum(row['selected_starts'] for row in rows),
        'minimum_safe_start_candidates': min((row['safe_start_candidates'] for row in rows), default=0),
        'maximum_safe_start_candidates': max((row['safe_start_candidates'] for row in rows), default=0),
        'maps_with_multiple_safe_components': sum(row['components_with_safe_starts'] > 1 for row in rows),
        'maps_with_more_safe_components_than_starts': sum(row['components_with_safe_starts'] > args.starts_per_map for row in rows),
        'maximum_components_with_safe_starts': max((row['components_with_safe_starts'] for row in rows), default=0),
        'maps_with_insufficient_starts': [row['map_id'] for row in rows if row['selected_starts'] < args.starts_per_map],
        'errors': errors,
        'coordinate_frame': 'downsampled by 2 then padded by 500, row/column',
        'component_connectivity': '4-neighbor, valid and traversable after conservative downsampling',
    }
    (root / 'start_positions_audit.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)
    return int(bool(errors or summary['maps_with_insufficient_starts']))


if __name__ == '__main__':
    raise SystemExit(main())
