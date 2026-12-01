#!/usr/bin/env python3
"""Plan, collect, resume, and verify large CPU exploration datasets.

Run ``python generate_lama_pairs.py --help``. Plans contain no absolute dataset
paths, so the same frozen plan can be copied from a workstation to Slurm.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
SCHEMA = 1
SOURCE_FILES = ('generate_lama_pairs.py', 'scripts/explore.py', 'scripts/sim_utils.py',
                'scripts/simple_mask_utils.py', 'scripts/lama_pair_collection.py',
                'scripts/collection_priors.py', 'scripts/generate_satellite_priors.py')


def source_fingerprints():
    # Normalize checkout line endings so a Windows-authored plan works on Linux.
    return {name: hashlib.sha256((ROOT / name).read_text(encoding='utf-8').encode('utf-8')).hexdigest()
            for name in SOURCE_FILES}


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.{}.tmp'.format(os.getpid()))
    try:
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(str(temporary), str(path))
    finally:
        if temporary.exists():
            temporary.unlink()


def read_plan(path):
    plan = json.loads(Path(path).read_text(encoding='utf-8'))
    body = {key: value for key, value in plan.items() if key != 'plan_id'}
    if plan.get('schema') != SCHEMA or identity(body)[:16] != plan.get('plan_id'):
        raise ValueError('Plan schema or fingerprint mismatch; create a fresh plan')
    return plan


def make_plan(args):
    import yaml
    maps_dir = args.maps_dir.resolve()
    manifest = maps_dir / 'manifest.csv'
    if not manifest.is_file():
        raise ValueError('Prepared maps require manifest.csv so source splits are preserved')
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        records = sorted(csv.DictReader(stream), key=lambda row: row['map_id'])
    if not records:
        raise ValueError('No maps in manifest')
    if args.limit_maps is not None and args.limit_maps < len(records):
        # A pilot spans native map sizes instead of testing only the first floor.
        ranked = sorted(records, key=lambda row: int(row['height']) * int(row['width']))
        count = args.limit_maps
        indices = ([len(ranked) // 2] if count == 1 else
                   [round(i * (len(ranked) - 1) / (count - 1)) for i in range(count)])
        records = sorted((ranked[i] for i in indices), key=lambda row: row['map_id'])
    split_names = {'Train': args.train_split, 'Validate': args.validate_split, 'Test': args.test_split}
    if len(set(split_names.values())) != 3:
        raise ValueError('Train, Validate and Test must use separate output split directories')
    for name in split_names.values():
        if not name or Path(name).name != name or name in ('.', '..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
            raise ValueError('Split names must contain only letters, numbers, underscores or hyphens')
    with args.config.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    # Freeze only settings used by nearest exploration, independent of personal
    # base.yaml map lists, CUDA selection, and plotting preferences.
    config = {key: config[key] for key in ('lidar_sim_configs', 'pred_vis_configs',
              'unknown_as_occ', 'use_distance_transform_for_planning', 'cur_pose_dist_threshold_m', 'upen_config')}
    maps = []
    used = set()
    for index, row in enumerate(records):
        map_id = row['map_id']
        if map_id in used or Path(map_id).name != map_id or map_id in ('.', '..'):
            raise ValueError('Invalid or repeated map ID: ' + map_id)
        used.add(map_id)
        source_split = row['split']
        if source_split not in split_names:
            raise ValueError('Unexpected source split: ' + source_split)
        maps.append(dict(index=index, map_id=map_id, source_split=source_split,
                         split=split_names[source_split],
                         source_shape=[int(row['height']), int(row['width'])],
                         occ_sha256=digest_file(maps_dir / map_id / 'occ_map.npy'),
                         valid_sha256=digest_file(maps_dir / map_id / 'valid_space.npy')))
    options = dict(starts_per_map=args.starts_per_map, snapshot_interval=args.snapshot_interval,
                   max_steps=args.max_steps, seed=args.seed, start_buffer=args.start_buffer,
                   target_known_fraction=args.target_known_fraction,
                   satellite=not args.no_satellite, uncertainty_samples=args.uncertainty_samples)
    plan = dict(schema=SCHEMA, options=options, exploration_config=config, maps=maps,
                source_fingerprints=source_fingerprints())
    plan['plan_id'] = identity(plan)[:16]
    if args.output.exists():
        previous = read_plan(args.output)
        if previous != plan:
            raise FileExistsError('Output plan differs; choose a new --output filename')
    else:
        atomic_json(args.output, plan)
    counts = Counter(row['source_split'] for row in maps)
    regular = args.max_steps // args.snapshot_interval + 1
    upper = regular + int(args.max_steps % args.snapshot_interval != 0)
    print(json.dumps(dict(plan_id=plan['plan_id'], maps=len(maps), maps_by_split=counts,
                          requested_runs=len(maps) * args.starts_per_map,
                          maximum_pairs=len(maps) * args.starts_per_map * upper,
                          output=str(args.output.resolve())), indent=2))


def run_name(plan, row, run_index):
    return '{}__map_{:06d}__run_{:03d}'.format(plan['plan_id'], row['index'], run_index)


def marker_path(data_root, plan, row, run_index):
    return Path(data_root) / '_collection' / plan['plan_id'] / (run_name(plan, row, run_index) + '.json')


def image_size(path, check_pixels=False):
    from PIL import Image
    with Image.open(path) as image:
        size = image.size
        image.verify()
    if check_pixels:
        with Image.open(path) as image:
            image.load()
    return size


def validate_run(record, data_root, plan, row, run_index, check_pixels=False):
    if (record.get('plan_id') != plan['plan_id'] or record.get('run_name') != run_name(plan, row, run_index)
            or record.get('status') != 'complete' or not record.get('snapshots')):
        raise ValueError('Run has no valid completion record')
    steps = []
    split_root = Path(data_root) / row['split']
    for sample in record['snapshots']:
        name = sample['sample_name']
        if Path(name).name != name or not name.startswith(record['run_name'] + '__step_'):
            raise ValueError('Invalid snapshot identity')
        sizes = [image_size(split_root / directory / (name + '.png'), check_pixels)
                 for directory in ('global_gt', 'global_obs')]
        if plan['options']['satellite']:
            prior_path = split_root / 'global_satellite' / (name + '.png')
            sizes.append(image_size(prior_path, check_pixels))
            if digest_file(prior_path) != record.get('prior_sha256'):
                raise ValueError('Satellite prior content mismatch: ' + name)
        if len(set(sizes)) != 1:
            raise ValueError('GT, observation and prior dimensions differ: ' + name)
        metadata = json.loads((split_root / 'sample_metadata' / (name + '.json')).read_text(encoding='utf-8'))
        if (metadata.get('sample_name') != name or metadata.get('plan_id') != plan['plan_id']
                or metadata.get('map_id') != row['map_id']
                or metadata.get('steps_completed') != sample['steps_completed']
                or (metadata.get('width'), metadata.get('height')) != sizes[0]):
            raise ValueError('Snapshot metadata identity mismatch: ' + name)
        steps.append(sample['steps_completed'])
    if steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != record['steps_completed']:
        raise ValueError('Snapshot timesteps are incomplete or repeated')
    interval = plan['options']['snapshot_interval']
    if not set(range(0, record['steps_completed'] + 1, interval)).issubset(steps):
        raise ValueError('Missing periodic snapshot')
    return len(steps)


_RUNTIME = None


def init_worker(plan):
    global _RUNTIME
    os.environ['MPLBACKEND'] = 'Agg'
    sys.path.insert(0, str(ROOT / 'scripts'))
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import cv2
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    from omegaconf import OmegaConf
    import explore
    config = dict(plan['exploration_config'])
    config.update(root_path=str(ROOT), log_iou=False, modes_to_test=['nearest'],
                  lama_device='cpu', mission_time=plan['options']['max_steps'], show_plt_freq=100)
    explore.collect_opts = OmegaConf.create(config)
    from lama_pair_collection import select_start_positions
    _RUNTIME = (np, explore, select_start_positions)


def clean_run_outputs(data_root, split, name):
    """Remove only the current owned run's files before deterministic replay."""
    for directory, suffix in [('global_gt', '.png'), ('global_obs', '.png'),
                              ('global_satellite', '.png'), ('sample_metadata', '.json')]:
        for path in (Path(data_root) / split / directory).glob(name + '__step_*' + suffix):
            path.unlink()


def collect_map(plan, row, maps_dir, data_root):
    if _RUNTIME is None:
        init_worker(plan)
    from scripts.collection_priors import _cache_lock
    state = Path(data_root) / '_collection' / plan['plan_id']
    with _cache_lock(state / ('map_{:06d}.lock'.format(row['index'])), timeout=1):
        log_path = state / 'logs' / ('map_{:06d}.log'.format(row['index']))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open('a', encoding='utf-8', buffering=1) as log:
            with redirect_stdout(log), redirect_stderr(log):
                return _collect_map(plan, row, maps_dir, data_root)


def _collect_map(plan, row, maps_dir, data_root):
    np, explore, select_starts = _RUNTIME
    options = plan['options']
    folder = Path(maps_dir) / row['map_id']
    # Verify source content once per map, not once for every starting position.
    for filename, key in [('occ_map.npy', 'occ_sha256'), ('valid_space.npy', 'valid_sha256')]:
        if digest_file(folder / filename) != row[key]:
            raise ValueError('Prepared map changed since plan creation: ' + str(folder / filename))
    seed = int(identity([options['seed'], row['map_id']])[:8], 16)
    loaded = explore.sim_utils.get_kth_occ_validspace_map(str(folder / 'occ_map.npy'), str(folder / 'valid_space.npy'))
    starts = select_starts(*loaded, count=options['starts_per_map'], seed=seed, buffer=options['start_buffer'])
    outcomes = []
    for run_index, start in enumerate(starts):
        name = run_name(plan, row, run_index)
        marker = marker_path(data_root, plan, row, run_index)
        if marker.exists():
            try:
                previous = json.loads(marker.read_text(encoding='utf-8'))
                pairs = validate_run(previous, data_root, plan, row, run_index)
                outcomes.append(dict(run_name=name, resumed=True, pairs=pairs))
                continue
            except (ValueError, OSError, KeyError):
                pass  # Interrupted or damaged runs are regenerated deterministically.
        clean_run_outputs(data_root, row['split'], name)
        random.seed((seed + run_index) % (2**32))
        np.random.seed((seed + run_index) % (2**32))
        metadata = dict(plan_id=plan['plan_id'], map_id=row['map_id'], source_split=row['source_split'],
                        run_index=run_index, seed=seed + run_index, start_pose=[int(v) for v in start],
                        coordinate_frame='half_resolution_with_500_pixel_padding',
                        source_occ_sha256=row['occ_sha256'], source_valid_sha256=row['valid_sha256'])
        run_args = dict(map_folder_path=str(folder), loaded_maps=loaded,
                        models_list=[], lama_model=None, lama_map_transform=None,
                        pred_vis_configs=plan['exploration_config']['pred_vis_configs'],
                        lidar_sim_configs=plan['exploration_config']['lidar_sim_configs'],
                        start_pose=start, modes_to_test=['nearest'],
                        unknown_as_occ=plan['exploration_config']['unknown_as_occ'],
                        use_distance_transform_for_planning=plan['exploration_config']['use_distance_transform_for_planning'],
                        upen_config=plan['exploration_config']['upen_config'],
                        max_steps=options['max_steps'], target_known_fraction=options['target_known_fraction'],
                        training_data_root=str(data_root), training_data_split=row['split'],
                        sample_name=name, sample_metadata=metadata,
                        snapshot_interval=options['snapshot_interval'], save_experiment_artifacts=False)
        started = time.monotonic()
        result = explore.run_exploration_comparison_for_map(run_args)
        if not result or result.get('error') or not result.get('snapshots'):
            raise RuntimeError('{}: {}'.format(name, (result or {}).get('error', 'No training pairs returned')))
        if options['satellite']:
            from scripts.collection_priors import ensure_cached_prior, link_prior
            split_root = Path(data_root) / row['split']
            first = split_root / 'global_gt' / (result['snapshots'][0]['sample_name'] + '.png')
            prior = ensure_cached_prior(first, Path(data_root) / '_satellite_cache',
                                        config={'uncertainty_samples': options['uncertainty_samples']},
                                        source_shape=row['source_shape'])
            for sample in result['snapshots']:
                link_prior(prior, split_root / 'global_satellite' / (sample['sample_name'] + '.png'))
            result['prior_cache_key'] = prior['cache_key']
            result['prior_sha256'] = prior['prior_sha256']
            result['prior_warnings'] = prior['warnings']
        result['exploration_status'] = result.get('status')
        result.update(plan_id=plan['plan_id'], run_name=name, status='complete',
                      map_id=row['map_id'], split=row['split'], start_pose=[int(v) for v in start],
                      elapsed_seconds=round(time.monotonic() - started, 3))
        validate_run(result, data_root, plan, row, run_index)
        atomic_json(marker, result)
        outcomes.append(dict(run_name=name, resumed=False, pairs=len(result['snapshots'])))
    if not starts:
        raise ValueError('No safe valid starting positions: ' + row['map_id'])
    # Explicitly record when tiny maps cannot supply all requested unique starts.
    atomic_json(Path(data_root) / '_collection' / plan['plan_id'] / ('map_{:06d}.json'.format(row['index'])),
                dict(map_id=row['map_id'], requested_starts=options['starts_per_map'],
                     actual_starts=len(starts), runs=outcomes))
    return dict(map_id=row['map_id'], runs=len(outcomes), pairs=sum(run['pairs'] for run in outcomes),
                resumed_runs=sum(run['resumed'] for run in outcomes))


def collect(args):
    plan = read_plan(args.plan)
    if plan.get('source_fingerprints') != source_fingerprints():
        raise ValueError('Collection code changed since plan creation; create a new plan before collecting')
    selected = [row for row in plan['maps'] if row['index'] % args.shards == args.shard_index]
    args.data_root.mkdir(parents=True, exist_ok=True)
    failures = []
    totals = Counter()
    # A map is the work unit: load arrays once and run its starts sequentially.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect_map, plan, row, str(args.maps_dir.resolve()), str(args.data_root.resolve())): row
                   for row in selected}
        for future in as_completed(futures):
            row = futures[future]
            try:
                result = future.result()
                totals.update({key: value for key, value in result.items() if key != 'map_id'})
                print(json.dumps(result), flush=True)
            except Exception:
                failure = dict(map_id=row['map_id'], error=traceback.format_exc())
                failures.append(failure)
                print(json.dumps(failure), file=sys.stderr, flush=True)
    report = dict(plan_id=plan['plan_id'], shard_index=args.shard_index, shards=args.shards,
                  selected_maps=len(selected), totals=dict(totals), failures=failures)
    atomic_json(args.data_root / '_collection' / plan['plan_id'] / ('shard_{:05d}.json'.format(args.shard_index)), report)
    print(json.dumps(report, indent=2))
    return int(bool(failures))


def verify(args):
    plan = read_plan(args.plan)
    totals = Counter()
    issues = []
    for row in plan['maps']:
        map_marker = args.data_root / '_collection' / plan['plan_id'] / ('map_{:06d}.json'.format(row['index']))
        try:
            summary = json.loads(map_marker.read_text(encoding='utf-8'))
            actual = summary['actual_starts']
            if not 0 < actual <= plan['options']['starts_per_map']:
                raise ValueError('Invalid actual start count')
            if actual < plan['options']['starts_per_map']:
                totals['maps_with_fewer_starts'] += 1
            for run_index in range(actual):
                record = json.loads(marker_path(args.data_root, plan, row, run_index).read_text(encoding='utf-8'))
                pairs = validate_run(record, args.data_root, plan, row, run_index, args.check_pixels)
                totals[row['split'] + '_pairs'] += pairs
                totals['runs'] += 1
            totals['maps'] += 1
        except (OSError, ValueError, KeyError) as error:
            issues.append(dict(map_id=row['map_id'], error=str(error)))
    report = dict(plan_id=plan['plan_id'], expected_maps=len(plan['maps']), totals=dict(totals), issues=issues)
    print(json.dumps(report, indent=2))
    if args.report:
        atomic_json(args.report, report)
    return int(bool(issues))


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command')
    commands.required = True
    plan = commands.add_parser('plan', help='Freeze source maps, splits, and collection settings')
    plan.add_argument('--maps-dir', type=Path, required=True)
    plan.add_argument('--output', type=Path, required=True)
    plan.add_argument('--config', type=Path, default=ROOT / 'configs' / 'base.yaml')
    plan.add_argument('--starts-per-map', type=positive, default=4)
    plan.add_argument('--snapshot-interval', type=positive, default=100)
    plan.add_argument('--max-steps', type=positive, default=2000)
    plan.add_argument('--seed', type=int, default=17)
    plan.add_argument('--start-buffer', type=positive, default=2)
    plan.add_argument('--target-known-fraction', type=float)
    plan.add_argument('--train-split', default='train_1')
    plan.add_argument('--validate-split', default='validate')
    plan.add_argument('--test-split', default='test')
    plan.add_argument('--uncertainty-samples', type=positive, default=16)
    plan.add_argument('--no-satellite', action='store_true')
    plan.add_argument('--limit-maps', type=positive, help='Pilot only: select this many maps spanning floor sizes')
    run = commands.add_parser('collect', help='Run a Slurm shard or collect locally on Linux')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--maps-dir', type=Path, required=True)
    run.add_argument('--data-root', type=Path, required=True)
    run.add_argument('--workers', type=positive, default=4)
    run.add_argument('--shards', type=positive, default=1)
    run.add_argument('--shard-index', type=int, default=0)
    check = commands.add_parser('verify', help='Check completion, timesteps, and all aligned image pairs')
    check.add_argument('--plan', type=Path, required=True)
    check.add_argument('--data-root', type=Path, required=True)
    check.add_argument('--report', type=Path)
    check.add_argument('--check-pixels', action='store_true', help='Also fully decode PNG pixels')
    args = parser.parse_args(argv)
    if args.command == 'plan':
        if args.target_known_fraction is not None and not 0 < args.target_known_fraction <= 1:
            parser.error('--target-known-fraction must be in (0, 1]')
        return make_plan(args) or 0
    if args.command == 'collect':
        if not 0 <= args.shard_index < args.shards:
            parser.error('--shard-index must be between zero and --shards minus one')
        return collect(args)
    return verify(args)


if __name__ == '__main__':
    raise SystemExit(main())
