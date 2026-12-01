#!/bin/bash -l
#SBATCH --job-name=generate-lama-pairs
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-31%8
#SBATCH --qos=eng
#SBATCH --output=logs/lama-pairs-%A_%a.out
#SBATCH --error=logs/lama-pairs-%A_%a.err

# Submit from the repository root after creating logs/ and a frozen plan.
# PLAN, MAPS_DIR and DATA_ROOT must be exported before sbatch.
# The default runs 8 array tasks concurrently, each with 4 CPU workers.
# No GPU, model weights, or dependency compilation is needed during collection.
set -euo pipefail
trap 'status=$?; echo "Collection stopped at line ${LINENO} (exit ${status})" >&2' ERR

REPO_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
: "${PLAN:?Export PLAN=/absolute/path/to/collection_plan.json}"
: "${MAPS_DIR:?Export MAPS_DIR=/absolute/path/to/prepared/maps}"
: "${DATA_ROOT:?Export DATA_ROOT=/absolute/path/to/output/pairs}"
cd "$REPO_ROOT"
[[ -f generate_lama_pairs.py && -f "$PLAN" && -d "$MAPS_DIR" ]] || {
    echo 'Missing repository, plan, or map directory.' >&2; exit 1;
}

# Inherit the current environment with CONDA_ENV=; otherwise activate pipe.
CONDA_ENV="${CONDA_ENV-pipe}"
if [[ -n "$CONDA_ENV" ]]; then
    CONDA_BASE="$(conda info --base)"
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    set +u
    conda activate "$CONDA_ENV"
    set -u
fi
PYTHON_BIN="${PYTHON_BIN:-python}"
WORKERS="${WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
if [[ ! "$WORKERS" =~ ^[1-9][0-9]*$ ]] || (( WORKERS > ${SLURM_CPUS_PER_TASK:-4} )); then
    echo 'WORKERS must be positive and no larger than allocated CPUs.' >&2; exit 1
fi
if [[ "${SLURM_ARRAY_TASK_MIN:-0}" != 0 || "${SLURM_ARRAY_TASK_STEP:-1}" != 1 ]]; then
    echo 'Use a contiguous array starting at zero (for example --array=0-31%8).' >&2; exit 1
fi
SHARDS="$(( ${SLURM_ARRAY_TASK_MAX:-0} + 1 ))"
SHARD_INDEX="${SLURM_ARRAY_TASK_ID:-0}"

# Each process handles one map and all its starts. Prevent library thread pools
# from multiplying the allocated CPU count inside every worker process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
export MALLOC_ARENA_MAX=2 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT/scripts:$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON_BIN" -c 'import numpy, scipy, cv2, torch, pyastar2d, range_libc, omegaconf; from PIL import Image; assert callable(getattr(range_libc, "PyOMap", None)), "Build the CPU range_libc extension once before collection"; print("CPU collection dependencies available")'
mkdir -p "$DATA_ROOT"
echo "Job ${SLURM_ARRAY_JOB_ID:-local}, shard $SHARD_INDEX/$SHARDS, workers $WORKERS"
"$PYTHON_BIN" -u generate_lama_pairs.py collect \
    --plan "$PLAN" --maps-dir "$MAPS_DIR" --data-root "$DATA_ROOT" \
    --workers "$WORKERS" --shards "$SHARDS" --shard-index "$SHARD_INDEX"
