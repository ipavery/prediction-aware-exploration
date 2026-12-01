"""Snapshot cadence, portable images, and disconnected-map start coverage."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from scripts.lama_pair_collection import SnapshotWriter, select_start_positions
import test_collect_lama_pairs as legacy


class StartSelectionTests(unittest.TestCase):
    def setUp(self):
        self.occ = np.ones((50, 90), dtype=float)
        self.valid = np.zeros_like(self.occ)
        self.occ[2:45, 2:40] = 0
        self.occ[10:40, 52:85] = 0
        self.valid[self.occ == 0] = 1

    def test_covers_disconnected_regions_and_spreads_additional_starts(self):
        starts = select_start_positions(self.occ, self.valid, count=4)
        self.assertEqual(len({tuple(p) for p in starts}), 4)
        self.assertTrue(any(p[1] < 40 for p in starts))
        self.assertTrue(any(p[1] > 52 for p in starts))
        for row, col in starts:
            self.assertEqual(self.valid[row, col], 1)
            self.assertTrue(np.all(self.occ[row-2:row+3, col-2:col+3] == 0))
        self.assertEqual(starts, select_start_positions(self.occ, self.valid, count=4))
        self.assertNotEqual(starts, select_start_positions(self.occ, self.valid, count=4, seed=18))

    def test_tiny_map_returns_available_distinct_starts(self):
        occ = np.ones((4, 4))
        occ[1, 1] = 0
        self.assertEqual(select_start_positions(occ, np.ones_like(occ), count=4, buffer=0), [[1, 1]])

    def test_no_safe_start_is_explicit(self):
        with self.assertRaisesRegex(ValueError, 'No valid free'):
            select_start_positions(self.occ, self.valid, buffer=100)


class SnapshotFileTests(unittest.TestCase):
    def test_damaged_shared_gt_cache_is_rebuilt_on_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            mapper = SimpleNamespace(gt_map=np.array([[0., 1.]]), obs_map=np.array([[0.5, 1.]]))
            first = SnapshotWriter(directory, 'train', 'first', padding=0).save(mapper, 0, 'initial')
            Path(first['gt_cache_path']).write_bytes(b'damaged image')
            retried = SnapshotWriter(directory, 'train', 'retry', padding=0).save(mapper, 0, 'initial')
            with Image.open(retried['gt_path']) as image:
                np.testing.assert_array_equal(np.asarray(image), [[0, 255]])

    def test_matching_pairs_share_one_ground_truth_and_survive_copy_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            gt = np.array([[0., 1.], [1., 0.]])
            mapper = SimpleNamespace(gt_map=gt, obs_map=np.full_like(gt, 0.5))
            writer = SnapshotWriter(directory, 'validate', 'map1_run0', padding=0,
                                    metadata={'source_split': 'Validate', 'start_pose': [501, 501]})
            first = writer.save(mapper, 0, 'initial')
            mapper.obs_map[0, 1] = 1
            with mock.patch('scripts.lama_pair_collection.os.link', side_effect=OSError('no links')):
                last = writer.save(mapper, 100, 'final')
            self.assertEqual(writer.save(mapper, 100, 'final'), last)
            self.assertEqual(len(list((Path(directory) / 'validate/map_gt').glob('*.png'))), 1)
            for record in (first, last):
                self.assertEqual(Path(record['gt_path']).name, Path(record['obs_path']).name)
                self.assertEqual(Path(record['gt_path']).read_bytes(), Path(first['gt_path']).read_bytes())
                with Image.open(record['gt_path']) as image:
                    np.testing.assert_array_equal(np.asarray(image), [[0, 255], [255, 0]])
                metadata = json.loads(Path(record['metadata_path']).read_text())
                self.assertEqual(metadata['source_split'], 'Validate')
                self.assertEqual(metadata['height'], 2)
            with Image.open(last['obs_path']) as image:
                np.testing.assert_array_equal(np.asarray(image), [[128, 255], [128, 128]])
            self.assertFalse(list(Path(directory).rglob('*.tmp*')))

    def test_failed_snapshot_does_not_commit_metadata_or_damage_earlier_pair(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            mapper = SimpleNamespace(gt_map=np.array([[0., 1.]]), obs_map=np.array([[0.5, 1.]]))
            writer = SnapshotWriter(directory, 'train', 'run', padding=0)
            initial = writer.save(mapper, 0, 'initial')
            initial_bytes = Path(initial['obs_path']).read_bytes()
            original = cv2.imwrite
            with mock.patch.object(cv2, 'imwrite', side_effect=lambda p, a: False if 'global_obs' in p else original(p, a)):
                with self.assertRaises(IOError):
                    writer.save(mapper, 100, 'interval')
            self.assertEqual(Path(initial['obs_path']).read_bytes(), initial_bytes)
            self.assertFalse((Path(directory) / 'train/sample_metadata/run__step_0000100.json').exists())
            self.assertFalse(list(Path(directory).rglob('*.tmp*')))


class SnapshotCadenceTests(legacy.CollectionExitTests):
    # Reuse the existing deterministic simulator fixture, but do not duplicate
    # its inherited regression cases under a second collection policy.
    def pair_path(self, folder):
        return Path(self.data_root) / 'train_3' / folder / 'sample__step_0000000.png'

    def run_snapshot_collection(self, max_steps=5, interval=2):
        self.namespace['collect_opts'].cur_pose_dist_threshold_m = 0
        with redirect_stdout(io.StringIO()):
            return self.namespace['run_exploration_for_map'](
                self.gt, '20261122_000000_test_503_503', [], None, None, {},
                {'pixel_per_meter': 1}, 'nearest', self.start, True, True,
                max_steps=max_steps, training_data_root=self.data_root,
                sample_name='sample', save_experiment_artifacts=False,
                snapshot_interval=interval, sample_metadata={'map_id': 'fixture'})

    def test_periodic_and_final_snapshots(self):
        result = self.run_snapshot_collection()
        self.assertEqual(result['status'], 'complete')
        self.assertEqual([r['steps_completed'] for r in result['snapshots']], [0, 2, 4, 5])
        self.assertEqual([r['phase'] for r in result['snapshots']], ['initial', 'interval', 'interval', 'final'])

    def test_final_at_interval_does_not_duplicate(self):
        result = self.run_snapshot_collection(max_steps=4)
        self.assertEqual([r['steps_completed'] for r in result['snapshots']], [0, 2, 4])
        self.assertEqual(len(list(Path(self.data_root).rglob('sample_metadata/*.json'))), 3)

    def test_no_frontiers_preserves_one_initial_snapshot(self):
        self.frontiers = np.empty((0, 2), dtype=int)
        result = self.run_snapshot_collection()
        self.assertEqual(result['status'], 'stopped')
        self.assertIsNone(result['error'])
        self.assertEqual([r['steps_completed'] for r in result['snapshots']], [0])

    def test_runtime_error_is_not_reported_as_complete(self):
        self.frontier_exception_after_moves = 0
        result = self.run_snapshot_collection()
        self.assertEqual(result['status'], 'error')
        self.assertIn('simulated frontier', result['error'])
        self.assertEqual([r['steps_completed'] for r in result['snapshots']], [0])


# Inherited legacy tests assert the legacy single-name output policy; leave
# those in CollectionExitTests and run only the four snapshot cases above here.
for _name in list(legacy.CollectionExitTests.__dict__):
    if _name.startswith('test_') and _name not in SnapshotCadenceTests.__dict__:
        setattr(SnapshotCadenceTests, _name, None)


if __name__ == '__main__':
    unittest.main()
