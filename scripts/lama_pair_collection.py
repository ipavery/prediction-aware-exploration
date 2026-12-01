"""Lightweight, deterministic helpers for large exploration collections.

This module deliberately does not import the simulator or any neural models.
Coordinates passed to ``select_start_positions`` are in the simulator's loaded
map frame (currently downsampled by two and padded by 500 pixels).
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np


def select_start_positions(occ_map, validspace_map, count=4, seed=17, buffer=2):
    """Choose distinct, reproducible starts, covering large valid components.

    The first starts cover disconnected valid components, largest first. Any
    remaining starts maximize distance from those already chosen. Candidate
    sampling caps the cost on very large floors without replacement.
    """
    from scipy.ndimage import distance_transform_cdt, label

    if count < 1 or buffer < 0:
        raise ValueError('count must be positive and buffer nonnegative')
    occ_map = np.asarray(occ_map)
    validspace_map = np.asarray(validspace_map)
    if occ_map.ndim != 2 or occ_map.shape != validspace_map.shape:
        raise ValueError('Expected matching two-dimensional occupancy and valid-space maps')
    free = occ_map == 0
    candidates_mask = free & (validspace_map > 0) & (distance_transform_cdt(free) > buffer)
    points = np.argwhere(candidates_mask)
    if not len(points):
        raise ValueError('No valid free starting position with buffer {}'.format(buffer))
    components, _ = label(free & (validspace_map > 0))
    point_components = components[tuple(points.T)]
    component_ids, sizes = np.unique(point_components, return_counts=True)
    component_order = component_ids[np.argsort(-sizes, kind='stable')]
    rng = np.random.default_rng(seed)
    chosen = []
    count = min(count, len(points))
    # Cover the largest disconnected regions before adding starts within them.
    for component in component_order[:count]:
        indices = np.flatnonzero(point_components == component)
        chosen.append(int(indices[rng.integers(len(indices))]))
    # Limit farthest-point comparisons while retaining the selected components.
    pool = (rng.choice(len(points), 50000, replace=False)
            if len(points) > 50000 else np.arange(len(points)))
    available = np.ones(len(pool), dtype=bool)
    nearest_distance = np.full(len(pool), np.inf)
    for index in chosen:
        delta = points[pool].astype(np.float64) - points[index]
        nearest_distance = np.minimum(nearest_distance, np.sum(delta * delta, axis=1))
        available &= pool != index
    while len(chosen) < count and available.any():
        scores = np.where(available, nearest_distance, -1)
        pool_index = int(np.argmax(scores))
        index = int(pool[pool_index])
        chosen.append(index)
        available[pool_index] = False
        delta = points[pool].astype(np.float64) - points[index]
        nearest_distance = np.minimum(nearest_distance, np.sum(delta * delta, axis=1))
    return [points[index].astype(int).tolist() for index in chosen]


def _atomic_json(path, record):
    temporary = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(record, sort_keys=True) + '\n', encoding='utf-8')
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


class SnapshotWriter:
    """Write matching image names, using one encoded GT per unique map grid.

    Metadata is committed last and acts as the pair's completion marker. GT
    links save space on supporting filesystems; copies are the portable fallback.
    One writer belongs to one run and deduplicates initial/interval/final steps.
    """

    def __init__(self, training_data_root, split, run_name, padding=500, metadata=None):
        if not run_name or Path(run_name).name != run_name or run_name in ('.', '..'):
            raise ValueError('run_name must be a simple filename stem')
        if not split or Path(split).name != split or split in ('.', '..'):
            raise ValueError('split must be a simple directory name')
        self.root = Path(training_data_root).resolve() / split
        self.run_name = run_name
        self.padding = padding
        self.metadata = dict(metadata or {})
        self.records = {}
        self.gt_cache_path = None
        for directory in ('global_gt', 'global_obs', 'sample_metadata', 'map_gt'):
            (self.root / directory).mkdir(parents=True, exist_ok=True)

    def save(self, mapper, steps_completed, phase):
        import cv2

        if steps_completed in self.records:
            return self.records[steps_completed]
        padding = self.padding
        gt = mapper.gt_map[padding:-padding, padding:-padding] if padding else mapper.gt_map
        obs = mapper.obs_map[padding:-padding, padding:-padding] if padding else mapper.obs_map
        if gt.ndim != 2 or not gt.size or gt.shape != obs.shape:
            raise ValueError('Expected matching nonempty GT and observation interiors')
        if not np.isin(gt, [0, 1]).all() or not np.isin(obs, [0, 0.5, 1]).all():
            raise ValueError('Expected binary GT and 0/0.5/1 observation labels')
        sample_name = '{}__step_{:07d}'.format(self.run_name, steps_completed)
        gt_path = self.root / 'global_gt' / (sample_name + '.png')
        obs_path = self.root / 'global_obs' / (sample_name + '.png')
        metadata_path = self.root / 'sample_metadata' / (sample_name + '.json')
        temporary_paths = []
        try:
            if self.gt_cache_path is None:
                image = np.rint(gt * 255).astype(np.uint8)
                digest = hashlib.sha256(str(image.shape).encode('ascii') + image.tobytes()).hexdigest()
                self.gt_cache_path = self.root / 'map_gt' / (digest + '.png')
                cached = (cv2.imread(str(self.gt_cache_path), cv2.IMREAD_GRAYSCALE)
                          if self.gt_cache_path.exists() else None)
                # A killed transfer or damaged inode must not poison every
                # subsequent retry that links to this content-addressed cache.
                if cached is None or not np.array_equal(cached, image):
                    temporary = self.gt_cache_path.with_name('.' + digest + '.' + uuid.uuid4().hex + '.tmp.png')
                    temporary_paths.append(temporary)
                    if not cv2.imwrite(str(temporary), image):
                        raise IOError('Failed to encode GT for {}'.format(sample_name))
                    os.replace(str(temporary), str(self.gt_cache_path))
            gt_temp = gt_path.with_name('.' + sample_name + '.' + uuid.uuid4().hex + '.tmp.png')
            obs_temp = obs_path.with_name('.' + sample_name + '.' + uuid.uuid4().hex + '.tmp.png')
            temporary_paths.extend((gt_temp, obs_temp))
            try:
                os.link(str(self.gt_cache_path), str(gt_temp))
            except OSError:
                shutil.copyfile(str(self.gt_cache_path), str(gt_temp))
            if not cv2.imwrite(str(obs_temp), np.rint(obs * 255).astype(np.uint8)):
                raise IOError('Failed to encode observation for {}'.format(sample_name))
            os.replace(str(gt_temp), str(gt_path))
            os.replace(str(obs_temp), str(obs_path))
            record = dict(self.metadata)
            record.update(sample_name=sample_name, run_name=self.run_name,
                          steps_completed=int(steps_completed), phase=phase,
                          height=int(gt.shape[0]), width=int(gt.shape[1]),
                          known_fraction=float(np.mean(obs != 0.5)),
                          gt_path=str(gt_path), obs_path=str(obs_path),
                          metadata_path=str(metadata_path),
                          gt_cache_path=str(self.gt_cache_path),
                          image_encoding={'gt': '0=free,255=occupied',
                                          'observation': '0=free,128=unknown,255=occupied'},
                          coordinate_frame='downsampled_by_2_then_padded_500')
            _atomic_json(metadata_path, record)
            self.records[steps_completed] = record
            print('Saved {} training pair {}: {} frontier steps, {:.1%} known interior cells'.format(
                phase, sample_name, steps_completed, record['known_fraction']), flush=True)
            return record
        finally:
            for temporary in temporary_paths:
                if temporary.exists():
                    temporary.unlink()
