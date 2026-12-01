Large exploration-pair collection from DatasetWithSplitFinal
===========================================================

The local dataset is prepared: 573 maps, preserving the original 399 Train,
78 Validate and 96 Test floors. All 686 valid-space masks are included; numbered
mask variants on a floor are unioned, rather than silently discarded.

Defaults: 4 distinct safe starts per map, 2,000 movement steps per run, snapshots
at step 0, 100, 200, ... and the final step. This requests 2,292 runs and at most
48,132 pairs. Runs finish earlier when frontiers are exhausted or unreachable,
so actual counts will be lower. A step is one simulator movement, up to three
planning-grid cells, followed by an accumulated lidar scan. The old 25%-known
early stop is disabled. --target-known-fraction can optionally enable it.

Each output split has matching basenames:
  train_1/global_gt/<plan>__map_000123__run_002__step_0000100.png
  train_1/global_obs/<same name>.png
  train_1/global_satellite/<same name>.png
  train_1/sample_metadata/<same name>.json
Validate maps go to validate/; Test maps go to test/. Maps and their starts
never move between source splits. Keep validate and test separate when training;
do not use test pairs for checkpoint selection. Output split names are options
on the plan command if your downstream training configuration needs other names.

GT images encode 0=free, 255=occupied. Observations add 128=unknown. Satellite
images encode 0=outside to 255=inside a simulated building footprint, including
soft uncertain edges (16 transforms by default). They are synthesized from the
saved GT silhouette, not real satellite imagery. Clean footprint extraction
closes small wall gaps and fills enclosed space; warnings for open/clipped
outlines are stored in each run record and should be checked in a pilot.

All images use the existing simulator's half-resolution map grid, with the
500-pixel simulation margin removed. The map coordinates in start metadata are
half-resolution WITH that margin. GT and satellite PNGs are cached per map and
hardlinked to matching names where supported; a copy fallback is automatic.
The artificial occupied border introduced by odd source dimensions is excluded
from footprint extraction, while saved GT geometry remains the simulator grid.
Do not edit linked PNG files in place. Hardlinks save storage, but copying or
zipping the completed dataset can expand it unless links are preserved.

Upload and install
------------------
Upload datasetwithsplitfinal_maps.tar.gz and lama_collection_update.zip.
In your existing isaac-test checkout on the cluster:

  cd /home/ipa28/prediction-aware-exploration
  unzip -o /path/to/lama_collection_update.zip
  mkdir -p logs
  mkdir -p /home/ipa28/nobackup/autodelete/lama_collection_inputs
  tar -xzf /home/ipa28/prediction-aware-exploration/datasets/datasetwithsplitfinal_maps.tar.gz \
      -C /home/ipa28/nobackup/autodelete/lama_collection_inputs
  conda activate pipe
  export MAPS_DIR=/home/ipa28/nobackup/autodelete/lama_collection_inputs/datasetwithsplitfinal_maps

Use the existing environment with the CPU range_libc extension and pyastar2d
already installed. No GPU or pretrained checkpoint is needed. The job checks
dependencies; it deliberately does not rebuild range_libc in concurrent jobs.
The existing README describes installing range_libc once if needed. Set
CONDA_ENV=your_environment_name before sbatch if you use a different environment;
set CONDA_ENV= to inherit the current environment without activating another.

Cluster smoke run first
----------------------
Use a separate small plan/output to verify the real Linux lidar/planner stack.
This selects the smallest, middle and largest floor sizes and requests one
start each, just five movement steps, while exercising satellite generation.

  python generate_lama_pairs.py plan --maps-dir "$MAPS_DIR" \
      --output collection_smoke_plan.json --limit-maps 3 \
      --starts-per-map 1 --max-steps 5 --snapshot-interval 2
  export PLAN="$PWD/collection_smoke_plan.json"
  export DATA_ROOT=/home/ipa28/nobackup/autodelete/lama_collection_smoke
  sbatch --array=0-0 --cpus-per-task=1 --mem=16G --time=01:00:00 \
      collect_lama_pairs.sbatch

Add the account/QoS/partition options required on your cluster (for example
--qos=eng if that is appropriate for your allocation). After the job finishes:

  python generate_lama_pairs.py verify --plan "$PLAN" \
      --data-root "$DATA_ROOT" --check-pixels --report smoke_validation.json

Inspect the paired PNGs plus _collection/<plan-id>/logs/map_*.log and run JSON
records. Verify dimensions, useful observation changes and footprint quality.
The tests run locally with deterministic simulator stand-ins; an end-to-end
compiled lidar/planner run still needs this Linux cluster smoke test.

Full collection
---------------
The delivered collection_plan.json already freezes all 573 converted maps and
the defaults above. It is portable: paths are supplied when collecting, and
source array hashes, settings and normalized collector source hashes are fixed.
Use that file, or create an identical/new plan after changing collection options:

  python generate_lama_pairs.py plan --maps-dir "$MAPS_DIR" \
      --output collection_plan.json --starts-per-map 4 \
      --snapshot-interval 100 --max-steps 2000
  export PLAN="$PWD/collection_plan.json"
  export DATA_ROOT=/home/ipa28/nobackup/autodelete/lama_pairs_final
  sbatch collect_lama_pairs.sbatch

The default array is 0-31%8: 32 shards total, at most 8 jobs active, each using
4 CPU workers and requesting 32 GB memory. That allows 32 maps/runs to progress
at once. A worker loads one map and runs its starts sequentially. Library thread
pools are limited to one thread per worker. Maps are distributed deterministically
across shards. Runtime depends on floor sizes and frontier behavior; the time
limit is not a completion estimate. Use pilot timing to adjust resources.

Collection also avoids unused nearest-planner raycasters, prediction buffers
and growing lidar-hit history. A planner bug that ignored unknown_as_occ was
fixed, so paths respect that existing setting. Geometry edge cases now choose
the lidar polygon containing the robot or report an error; no debugger can
pause a batch worker waiting for interactive input.

Tune parallelism at submission, for example:
  sbatch --array=0-63%16 --cpus-per-task=4 --mem=32G collect_lama_pairs.sbatch
This permits 64 simultaneous exploration processes if the scheduler grants
all resources. To reduce memory pressure, export WORKERS=2 while retaining the
desired per-job memory. The shard array must start at zero and have step one.

Resume and verify
-----------------
Resubmit the same PLAN and DATA_ROOT; completed runs are verified and skipped.
Interrupted/damaged runs restart deterministically from their beginning, with
only that run's old files removed. Runs are committed complete only after all
GT/observation/prior/metadata files validate. This resumes whole runs, not an
individual simulator timestep. Each map has a process lock so overlapping
submissions cannot write the same run concurrently.

For a partial failure, resubmit the SAME complete array specification, or run a
specific original shard using the CLI and the original total shard count:
  python generate_lama_pairs.py collect --plan "$PLAN" --maps-dir "$MAPS_DIR" \
      --data-root "$DATA_ROOT" --workers 4 --shards 32 --shard-index 7
Do not use sbatch --array=7 on its own: the script requires a zero-based array
to derive its total shard count. Changing total shards is safe with the same
plan, but reruns source checks and repartitions the work.

After all shards finish:
  python generate_lama_pairs.py verify --plan "$PLAN" \
      --data-root "$DATA_ROOT" --check-pixels --report collection_validation.json

The verifier reports counts by split, missing maps and invalid pairs; failures
exit nonzero. Run records retain exploration_status and termination_reason so
an exhausted frontier or wall-hit stop can be distinguished from max_steps.
A stopped run's collected observations remain useful, but inspect frequent
very short trajectories before increasing collection scale. Runtime exceptions
are failures and are retried on resubmission, never silently marked complete.
GT/prior cache files are outside global_gt/global_obs/global_satellite, so a
training loader sees only the intended matching samples.

Reproducibility and local checks
-------------------------------
Change starts, interval, max steps or prior uncertainty through a new plan:
  python generate_lama_pairs.py plan --maps-dir "$MAPS_DIR" \
      --output collection_more_starts.json --starts-per-map 8 \
      --snapshot-interval 50 --max-steps 3000 --uncertainty-samples 32
Keep new plans in a separate DATA_ROOT to make training-set selection simple.
Changing collector code also requires a new plan, preventing mixed behavior.

To rebuild inputs rather than upload the prepared archive:
  python prepare_kth_maps.py --source /path/to/DatasetWithSplitFinal \
      --output "$MAPS_DIR"
  python audit_prepared_maps.py --maps-root "$MAPS_DIR"
The converter accepts nested extracted folders and has --resume to compare
existing outputs against source, plus --overwrite for deliberate replacement.

Focused and regression tests (no GPU or compiled lidar needed):
  python -m unittest discover -s tests -v
  bash -n collect_lama_pairs.sbatch
