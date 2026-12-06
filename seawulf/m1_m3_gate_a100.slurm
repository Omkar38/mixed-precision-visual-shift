#!/bin/bash -l
#SBATCH --job-name=mpvs_gate
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
# Both pre-sweep gates in ONE submission, because a queue wait costs more than
# the compute does. Submitting the audit and the pilot separately means paying
# that wait twice in series. Trimmed to 32G and 2h so the backfill scheduler
# can slot it into gaps rather than queueing it behind full-node jobs.
#SBATCH --time=02:00:00
#SBATCH --output=/gpfs/scratch/%u/results/mpvs_gate_%j.out
#SBATCH --error=/gpfs/scratch/%u/results/mpvs_gate_%j.err

# mkdir -p /gpfs/scratch/$USER/results BEFORE sbatch.
#   scontrol update JobId=<id> MailType=BEGIN,END,FAIL MailUser=<your address>
set -euo pipefail

ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
REPO="$ROOT/mixed-precision-visual-shift"
PY="$RESULTS/venv/bin/python"
MODEL_PATH="$RESULTS/models/SmolVLM2-2.2B-Instruct"
RUN_DIR="$RESULTS/mpvs_gate_$SLURM_JOB_ID"

VARIANTS="${MPVS_VARIANTS:?set MPVS_VARIANTS (source private/env.sh first)}"
IMAGE_ROOT="${MPVS_IMAGE_ROOT:?set MPVS_IMAGE_ROOT (source private/env.sh first)}"
PILOT_CANDIDATE="${MPVS_PILOT_CANDIDATE:-v-fp16_c-fp16_l-fp16}"
PILOT_LIMIT="${MPVS_PILOT_LIMIT:-240}"

mkdir -p "$RUN_DIR/tmp" "$RUN_DIR/candidates" \
         "$RESULTS/cuda_cache" "$RESULTS/hf_cache" "$RESULTS/torch_cache"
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
"$PY" -m pip freeze > "$RUN_DIR/python_packages.txt"
# Informational only: torch ships its own CUDA runtime, so a missing
# nvidia-smi on PATH must not abort an otherwise healthy job.
nvidia-smi -q > "$RUN_DIR/nvidia_smi.txt" 2>/dev/null || echo "nvidia-smi unavailable"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>/dev/null || true

"$PY" - <<'PY'
import torch, bitsandbytes
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ERROR: PyTorch cannot access an allocated CUDA GPU.")
print("GPU:", torch.cuda.get_device_name(0),
      "| capability:", ".".join(map(str, torch.cuda.get_device_capability(0))))
print("bitsandbytes:", bitsandbytes.__version__)
PY

echo
echo "################ GATE 1: eight-candidate audit ################"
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
for candidate in "${CANDIDATES[@]}"; do
    echo "--- $candidate ---"
    set +e
    "$PY" -m mpvs.cli audit \
        --candidate "$candidate" \
        --model-id "$MODEL_PATH" \
        --device cuda \
        --smoke-inference \
        --output "$RUN_DIR/candidates/$candidate.json"
    echo "$candidate exit=$?" >> "$RUN_DIR/candidate_exit_codes.txt"
    set -e
done

# summarize exits 4 when acceptance is not met. That is information, not a
# reason to abort before the T4 comparison that explains which candidates
# failed and by how much.
set +e
"$PY" -m mpvs.cli summarize "$RUN_DIR"/candidates/*.json \
    --output "$RUN_DIR/m1-audit-a100-summary.json"
echo "summarize exit=$?"
set -e

set +e
"$PY" seawulf/verify_against_t4.py \
    --reference seawulf/t4_reference.json \
    --output "$RUN_DIR/t4_reproduction.json" \
    "$RUN_DIR"/candidates/*.json
gate1=$?
set -e

if [[ $gate1 -ne 0 ]]; then
    echo
    echo "GATE 1 FAILED. Weight storage did not reproduce, so the frozen memory"
    echo "caps are not valid on this environment. Stopping before the pilot:"
    echo "throughput numbers would be measured on configurations we cannot"
    echo "attribute to the audited grid."
    exit $gate1
fi

echo
echo "################ GATE 2: throughput pilot ################"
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
echo "################ projected sweep cost ################"
"$PY" - "$RUN_DIR/pilot_summary.json" <<'PY'
import json, sys
t = json.load(open(sys.argv[1]))["throughput"]
per = t.get("seconds_per_generated_answer")
if not per:
    raise SystemExit("No answers generated; cannot project cost.")
print(f"measured      : {per:.3f} s/answer ({t['answers_per_hour']:.0f}/hour)")
print(f"invalid rate  : {t['invalid_answers']}/{t['generated']}")
print()
for label, answers in (("CelebA  (5,510 x 8)", 44_080), ("POPE   (11,592 x 8)", 92_736)):
    hours = answers * per / 3600.0
    print(f"{label:<22} {answers:>7,} answers  {hours:6.1f} GPU-h total"
          f"  {hours/8:5.2f} h per candidate")
print()
print("Set --time in m3_sweep_a100.slurm from the per-candidate figure, plus")
print("about 10 minutes for model loading, then round up.")
PY

echo
echo "BOTH GATES PASSED: $RUN_DIR"
echo "Audit summary: $RUN_DIR/m1-audit-a100-summary.json"
echo "Next: sbatch seawulf/m3_sweep_a100.slurm"
