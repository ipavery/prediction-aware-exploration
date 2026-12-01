"""End-to-end collection bookkeeping with real images and a small simulator stub.

These tests need NumPy, Pillow, OpenCV, and PyYAML, but no model, GPU, or range_libc.
"""

from concurrent.futures import Future
from contextlib import redirect_stderr, redirect_stdout
import copy
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

import generate_lama_pairs as runner
from scripts.lama_pair_collection import SnapshotWriter


class PairCollectionRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.maps = self.root / 'maps'
        self.maps.mkdir()
        self.data = self.root / 'pairs'
        self.plan_path = self.root / 'plan.json'
        gt = np.zeros((48, 64), dtype=np.uint8)
        gt[10:38, 12] = gt[10:38, 51] = 1
        gt[10, 12:52] = gt[37, 12:52] = 1
        self.gt = gt
        rows = []
        for index, split in enumerate(('Train', 'Validate', 'Test')):
            map_id = 'map_{}'.format(index)
            folder = self.maps / map_id
            folder.mkdir()
            source = np.repeat(np.repeat(gt, 2, axis=0), 2, axis=1)
            np.save(folder / 'occ_map.npy', np.where(source, 0, 254).astype(np.uint8))
            np.save(folder / 'valid_space.npy', np.ones_like(source))
            rows.append(dict(map_id=map_id, split=split, height=source.shape[0], width=source.shape[1]))
        with (self.maps / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=['map_id', 'split', 'height', 'width'])
            writer.writeheader()
            writer.writerows(rows)
        self.plan = self.make_plan()
        self.row = self.plan['maps'][0]
        self.explore_calls = []
        self.load_calls = []

        def load_map(occ_path, valid_path):
            self.load_calls.append(occ_path)
            return (np.load(occ_path)[::2, ::2] == 0).astype(float), np.load(valid_path)[::2, ::2]

        def explore(arguments):
            self.explore_calls.append(arguments)
            mapper = SimpleNamespace(gt_map=arguments['loaded_maps'][0],
                                     obs_map=np.full(self.gt.shape, 0.5))
            writer = SnapshotWriter(arguments['training_data_root'], arguments['training_data_split'],
                                    arguments['sample_name'], padding=0,
                                    metadata=arguments['sample_metadata'])
            interval, final = arguments['snapshot_interval'], arguments['max_steps']
            steps = list(range(0, final + 1, interval))
            if steps[-1] != final:
                steps.append(final)
            for index, step in enumerate(steps):
                mapper.obs_map[10:11 + index, 12:52] = mapper.gt_map[10:11 + index, 12:52]
                writer.save(mapper, step, 'initial' if step == 0 else 'interval' if step % interval == 0 else 'final')
            return dict(status='stopped', error=None, steps_completed=final,
                        snapshots=list(writer.records.values()), duration_seconds=0.01)

        fake_explore = SimpleNamespace(sim_utils=SimpleNamespace(get_kth_occ_validspace_map=load_map),
                                       run_exploration_comparison_for_map=explore)
        choose = lambda occ, valid, count, seed, buffer: [[20, 20 + 5 * i] for i in range(count)]
        self.runtime = mock.patch.object(runner, '_RUNTIME', (np, fake_explore, choose))
        self.runtime.start()
        self.addCleanup(self.runtime.stop)

    def make_plan(self, maps=None, output=None, **overrides):
        args = dict(maps_dir=maps or self.maps, output=output or self.plan_path,
                    config=runner.ROOT / 'configs' / 'base.yaml', starts_per_map=2,
                    snapshot_interval=100, max_steps=201, seed=17, start_buffer=2,
                    target_known_fraction=None, no_satellite=False, uncertainty_samples=2,
                    train_split='train_1', validate_split='validate', test_split='test', limit_maps=None)
        args.update(overrides)
        with redirect_stdout(io.StringIO()):
            runner.make_plan(SimpleNamespace(**args))
        return runner.read_plan(args['output'])

    def collect_map(self, row=None):
        with redirect_stdout(io.StringIO()):
            return runner.collect_map(self.plan, row or self.row, self.maps, self.data)

    def record(self, run=0):
        return json.loads(runner.marker_path(self.data, self.plan, self.row, run).read_text(encoding='utf-8'))

    def test_plan_is_portable_and_preserves_source_splits(self):
        relocated = self.root / 'relocated_maps'
        shutil.copytree(self.maps, relocated)
        second = self.make_plan(maps=relocated, output=self.root / 'relocated.json')
        self.assertEqual(self.plan, second)
        self.assertEqual({row['source_split']: row['split'] for row in second['maps']},
                         {'Train': 'train_1', 'Validate': 'validate', 'Test': 'test'})
        self.assertNotIn(str(self.maps), json.dumps(self.plan))
        changed = self.make_plan(output=self.root / 'changed.json', snapshot_interval=50)
        self.assertNotEqual(self.plan['plan_id'], changed['plan_id'])

    def test_plan_rejects_tampering_and_overwriting_different_settings(self):
        self.assertEqual(self.make_plan(), self.plan)
        with self.assertRaises(FileExistsError):
            self.make_plan(seed=99)
        changed = copy.deepcopy(self.plan)
        changed['options']['seed'] += 1
        self.plan_path.write_text(json.dumps(changed), encoding='utf-8')
        with self.assertRaises(ValueError):
            runner.read_plan(self.plan_path)

    def test_plan_rejects_split_leakage(self):
        with self.assertRaises(ValueError):
            self.make_plan(output=self.root / 'bad.json', validate_split='train_1')

    def test_pilot_limit_uses_a_stable_subset_and_records_original_shapes(self):
        pilot = self.make_plan(output=self.root / 'pilot.json', limit_maps=2)
        self.assertEqual([row['map_id'] for row in pilot['maps']], ['map_0', 'map_2'])
        self.assertEqual([row['source_shape'] for row in pilot['maps']], [[96, 128], [96, 128]])
        single = self.make_plan(output=self.root / 'single.json', limit_maps=1)
        self.assertEqual(single['maps'][0]['map_id'], 'map_1')

    def test_collection_writes_all_steps_with_matching_priors_and_loads_map_once(self):
        result = self.collect_map()
        self.assertEqual((result['runs'], result['pairs'], result['resumed_runs']), (2, 8, 0))
        self.assertEqual(len(self.explore_calls), 2)
        self.assertEqual(len(self.load_calls), 1)
        self.assertNotEqual(self.explore_calls[0]['start_pose'], self.explore_calls[1]['start_pose'])
        for run in range(2):
            record = self.record(run)
            self.assertEqual([sample['steps_completed'] for sample in record['snapshots']], [0, 100, 200, 201])
            self.assertTrue(record['prior_cache_key'])
            self.assertEqual(runner.validate_run(record, self.data, self.plan, self.row, run, True), 4)
            for sample in record['snapshots']:
                for directory in ('global_gt', 'global_obs', 'global_satellite'):
                    with Image.open(self.data / 'train_1' / directory / (sample['sample_name'] + '.png')) as image:
                        self.assertEqual(image.size, (64, 48))

    def test_valid_resume_skips_simulation_and_ignores_unrelated_old_pairs(self):
        self.collect_map()
        Image.new('L', (4, 4)).save(self.data / 'train_1' / 'global_gt' / 'old_unrelated.png')
        result = self.collect_map()
        self.assertEqual(result['resumed_runs'], 2)
        self.assertEqual(result['pairs'], 8)
        self.assertEqual(len(self.explore_calls), 2)

    def test_missing_output_retries_only_affected_run(self):
        self.collect_map()
        sample = self.record()['snapshots'][1]['sample_name']
        (self.data / 'train_1' / 'global_obs' / (sample + '.png')).unlink()
        result = self.collect_map()
        self.assertEqual(result['resumed_runs'], 1)
        self.assertEqual(len(self.explore_calls), 3)
        self.assertEqual(runner.validate_run(self.record(), self.data, self.plan, self.row, 0), 4)

    def test_valid_png_with_wrong_prior_hash_is_detected_and_repaired(self):
        self.collect_map()
        record = self.record()
        sample = record['snapshots'][1]['sample_name']
        destination = self.data / 'train_1' / 'global_satellite' / (sample + '.png')
        # Replace this filename without mutating the shared cache/hardlink inode.
        temporary = destination.with_name('replacement.png')
        Image.new('L', (64, 48), 0).save(temporary)
        temporary.replace(destination)
        with self.assertRaises(ValueError):
            runner.validate_run(record, self.data, self.plan, self.row, 0)
        result = self.collect_map()
        self.assertEqual(result['resumed_runs'], 1)
        self.assertEqual(len(self.explore_calls), 3)
        self.assertEqual(runner.validate_run(self.record(), self.data, self.plan, self.row, 0), 4)

    def test_validation_rejects_missing_duplicate_and_wrong_final_timesteps(self):
        self.collect_map()
        record = self.record()
        missing = copy.deepcopy(record)
        missing['snapshots'].pop(1)
        duplicate = copy.deepcopy(record)
        duplicate['snapshots'].insert(1, copy.deepcopy(duplicate['snapshots'][0]))
        wrong_final = copy.deepcopy(record)
        wrong_final['steps_completed'] += 1
        for invalid in (missing, duplicate, wrong_final):
            with self.subTest(steps=[s['steps_completed'] for s in invalid['snapshots']]), self.assertRaises(ValueError):
                runner.validate_run(invalid, self.data, self.plan, self.row, 0)
        sample = record['snapshots'][0]['sample_name']
        metadata = self.data / 'train_1' / 'sample_metadata' / (sample + '.json')
        metadata.write_text(json.dumps({'sample_name': 'wrong'}), encoding='utf-8')
        with self.assertRaises(ValueError):
            runner.validate_run(record, self.data, self.plan, self.row, 0)

    def test_source_change_is_rejected_before_simulation(self):
        source = self.maps / self.row['map_id'] / 'valid_space.npy'
        np.save(source, np.zeros_like(self.gt))
        with self.assertRaises(ValueError):
            self.collect_map()
        self.assertFalse(self.explore_calls)

    def test_shards_partition_maps_once_and_failure_is_reported(self):
        submitted = []
        failures = set()

        class InlinePool:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def submit(self, function, plan, row, maps, data):
                submitted.append(row['index'])
                future = Future()
                if row['index'] in failures:
                    future.set_exception(RuntimeError('simulated map failure'))
                else:
                    future.set_result(dict(map_id=row['map_id'], runs=2, pairs=8, resumed_runs=0))
                return future

        with mock.patch.object(runner, 'ProcessPoolExecutor', InlinePool), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            for index in (0, 1):
                args = SimpleNamespace(plan=self.plan_path, maps_dir=self.maps, data_root=self.data,
                                       workers=2, shards=2, shard_index=index)
                self.assertEqual(runner.collect(args), 0)
            self.assertEqual(sorted(submitted), [0, 1, 2])
            failures.add(1)
            self.assertEqual(runner.collect(args), 1)
        report = self.data / '_collection' / self.plan['plan_id'] / 'shard_00001.json'
        self.assertIn('simulated map failure', json.loads(report.read_text(encoding='utf-8'))['failures'][0]['error'])


if __name__ == '__main__':
    unittest.main()
