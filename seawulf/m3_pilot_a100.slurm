#!/bin/bash -l
#SBATCH --job-name=mpvs_m3_pilot
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
# Deliberately small. This job exists to answer one question: what is the
# steady-state seconds-per-answer? Every downstream decision about whether the
# full design is affordable depends on it. A 40 min request backfills into gaps
# between large jobs instead of queueing behind them.
#SBATCH --time=00:40:00
#SBATCH --output=/gpfs/scratch/%u/results/mpvs_m3_pilot_%j.out
#SBATCH --error=/gpfs/scratch/%u/results/mpvs_m3_pilot_%j.err

# mkdir -p /gpfs/scratch/$USER/results BEFORE sbatch: Slurm expands %u in the
# log paths but not shell variables, so the directory must already exist.
#
# Mail is not configured here because the address would be a personal detail in
# a tracked file. Add it after submitting, the same way as before:
#   scontrol update JobId=<id> MailType=BEGIN,END,FAIL MailUser=<your address>
set -euo pipefail

ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
REPO="$ROOT/mixed-precision-visual-shift"
PY="$RESULTS/venv/bin/python"
MODEL_PATH="$RESULTS/models/SmolVLM2-2.2B-Instruct"
RUN_DIR="$RESULTS/mpvs_m3_pilot_$SLURM_JOB_ID"

# Set these to the private CelebA manifest and image root before submitting.
VARIANTS="${MPVS_VARIANTS:?set MPVS_VARIANTS to the variant manifest JSONL}"
IMAGE_ROOT="${MPVS_IMAGE_ROOT:?set MPVS_IMAGE_ROOT to the CelebA image directory}"
PILOT_CANDIDATE="${MPVS_PILOT_CANDIDATE:-v-fp16_c-fp16_l-fp16}"
PILOT_LIMIT="${MPVS_PILOT_LIMIT:-240}"

mkdir -p "$RUN_DIR/tmp" "$RESULTS/cuda_cache" "$RESULTS/hf_cache" "$RESULTS/torch_cache"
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
[[ -d "$IMAGE_ROOT" ]] || { echo "ERROR: no image root at $IMAGE_ROOT" >&2; exit 1; }

cd "$REPO"
git rev-parse HEAD > "$RUN_DIR/git_commit.txt"
"$PY" -m pip freeze > "$RUN_DIR/python_packages.txt"
# Informational only: torch ships its own CUDA runtime, so a missing
# nvidia-smi on PATH must not abort an otherwise healthy job.
nvidia-smi -q > "$RUN_DIR/nvidia_smi.txt" 2>/dev/null || echo "nvidia-smi unavailable"

# The pilot writes to its own cache so a throughput probe can never be mistaken
# for part of the real sweep.
echo "Pilot: candidate=$PILOT_CANDIDATE limit=$PILOT_LIMIT"
"$PY" -m mpvs.cli m3-run \
    --candidate "$PILOT_CANDIDATE" \
    --variants "$VARIANTS" \
    --image-root "$IMAGE_ROOT" \
    --cache "$RUN_DIR/pilot_cache.jsonl" \
    --model-id "$MODEL_PATH" \
    --device cuda \
    --limit "$PILOT_LIMIT" \
    --summary "$RUN_DIR/pilot_summary.json"

echo
echo "=== projected cost of the full sweep ==="
"$PY" - "$RUN_DIR/pilot_summary.json" <<'PY'
import json, sys
summary = json.load(open(sys.argv[1]))
t = summary["throughput"]
per = t.get("seconds_per_generated_answer")
if not per:
    raise SystemExit("No answers generated; cannot project cost.")
print(f"measured: {per:.3f} s/answer ({t['answers_per_hour']:.0f} answers/hour)")
print(f"invalid-answer rate in pilot: {t['invalid_answers']}/{t['generated']}")
for label, answers in (("CelebA only (1,102 x 5 x 8)", 44_080), ("both domains", 88_000)):
    hours = answers * per / 3600.0
    print(f"  {label:<30} {answers:>7,} answers -> {hours:6.1f} GPU-hours "
          f"({hours/8:5.1f} h per candidate)")
PY

echo
echo "Pilot complete: $RUN_DIR"
echo "Use the per-candidate hours above to set --time in m3_sweep_a100.slurm."
