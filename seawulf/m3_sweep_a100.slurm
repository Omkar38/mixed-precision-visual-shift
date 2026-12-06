#!/bin/bash -l
#SBATCH --job-name=mpvs_m3_sweep
#SBATCH --partition=a100-long
#SBATCH --array=0-7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
# One array task per audited candidate. Set --time from the pilot's measured
# seconds-per-answer, not from a guess. The sweep is resumable, so a task that
# hits the walltime loses nothing but the record it was mid-way through:
# resubmit the same array and finished work is skipped from the cache.
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/gpfs/scratch/%u/results/mpvs_m3_sweep_%A_%a.out
#SBATCH --error=/gpfs/scratch/%u/results/mpvs_m3_sweep_%A_%a.err

# mkdir -p /gpfs/scratch/$USER/results BEFORE sbatch.
#   scontrol update JobId=<id> MailType=END,FAIL MailUser=<your address>
set -euo pipefail

ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
REPO="$ROOT/mixed-precision-visual-shift"
PY="$RESULTS/venv/bin/python"
MODEL_PATH="$RESULTS/models/SmolVLM2-2.2B-Instruct"

VARIANTS="${MPVS_VARIANTS:?set MPVS_VARIANTS to the variant manifest JSONL}"
IMAGE_ROOT="${MPVS_IMAGE_ROOT:?set MPVS_IMAGE_ROOT to the CelebA image directory}"

# One cache file PER CANDIDATE. Eight array tasks appending to a single file
# on GPFS is not safe: an append larger than the filesystem's atomic write size
# can interleave with another node's and corrupt both lines. Separate shards
# remove the shared writer; m4 reads the whole directory.
SWEEP_ID="${MPVS_SWEEP_ID:-celeba-core-v1}"
CACHE_DIR="$RESULTS/cache/$SWEEP_ID"
RUN_DIR="$RESULTS/mpvs_m3_sweep_${SLURM_ARRAY_JOB_ID}/task_${SLURM_ARRAY_TASK_ID}"

CANDIDATES=(
    v-fp16_c-fp16_l-fp16
    v-fp16_c-fp16_l-nf4
    v-fp16_c-nf4_l-fp16
    v-fp16_c-nf4_l-nf4
    v-nf4_c-fp16_l-fp16
    v-nf4_c-fp16_l-nf4
    v-nf4_c-nf4_l-fp16
    v-nf4_c-nf4_l-nf4
)
CANDIDATE="${CANDIDATES[$SLURM_ARRAY_TASK_ID]}"
CACHE="$CACHE_DIR/$CANDIDATE.jsonl"

mkdir -p "$RUN_DIR/tmp" "$CACHE_DIR" "$RESULTS/cuda_cache" \
         "$RESULTS/hf_cache" "$RESULTS/torch_cache"
export HF_HOME="$RESULTS/hf_cache"
export TORCH_HOME="$RESULTS/torch_cache"
export XDG_CACHE_HOME="$RESULTS/cache"
export CUDA_CACHE_PATH="$RESULTS/cuda_cache"
export TMPDIR="$RUN_DIR/tmp"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

# Module trees differ between the login node and the A100 nodes, so the
# environment setup is shared and tolerant. See seawulf/_job_env.sh.
. "$REPO/seawulf/_job_env.sh"

[[ -f "$MODEL_PATH/config.json" ]] || { echo "ERROR: run seawulf/stage_model.sh first" >&2; exit 1; }
[[ -f "$VARIANTS" ]] || { echo "ERROR: no variant manifest at $VARIANTS" >&2; exit 1; }

cd "$REPO"
git rev-parse HEAD > "$RUN_DIR/git_commit.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$RUN_DIR/gpu.txt" 2>/dev/null || true

echo "=== task $SLURM_ARRAY_TASK_ID -> candidate $CANDIDATE ==="
echo "cache shard: $CACHE"

# A non-zero exit from m3-run means infrastructure failures occurred. Those are
# recorded and retried on the next submission rather than silently accepted.
set +e
"$PY" -m mpvs.cli m3-run \
    --candidate "$CANDIDATE" \
    --variants "$VARIANTS" \
    --image-root "$IMAGE_ROOT" \
    --cache "$CACHE" \
    --model-id "$MODEL_PATH" \
    --device cuda \
    --summary "$RUN_DIR/run_summary.json"
status=$?
set -e

echo "m3-run exit=$status"
if [[ $status -ne 0 ]]; then
    echo "Infrastructure failures occurred. Resubmit this array task; cached"
    echo "answers are skipped and only the failed variants are retried."
fi
echo "Task complete: $RUN_DIR"
exit $status
