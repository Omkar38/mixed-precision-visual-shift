#!/bin/bash -l
#SBATCH --job-name=mpvs_m1_audit
#SBATCH --partition=a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=60G
# Eight fresh loads of a 2.2B checkpoint from GPFS plus NF4 conversion and one
# short generation each. On the T4 a single candidate took roughly four
# minutes end to end, so one hour is generous. Keep the request short: a long
# walltime pushes the job behind a saturated a100 queue, while a short one
# lets the backfill scheduler slot it between larger jobs.
#SBATCH --time=01:00:00
#SBATCH --output=/gpfs/scratch/%u/results/mpvs_m1_audit_%j.out
#SBATCH --error=/gpfs/scratch/%u/results/mpvs_m1_audit_%j.err

# Important: mkdir -p /gpfs/scratch/$USER/results BEFORE sbatch. Slurm expands
# %u in the log paths above but does NOT expand shell variables there, so the
# directory must already exist or the job dies on its first write.
set -euo pipefail

ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
REPO="$ROOT/mixed-precision-visual-shift"
PY="$RESULTS/venv/bin/python"
MODEL_PATH="$RESULTS/models/SmolVLM2-2.2B-Instruct"
RUN_DIR="$RESULTS/mpvs_m1_audit_$SLURM_JOB_ID"

mkdir -p "$RUN_DIR/tmp" "$RUN_DIR/candidates" \
         "$RESULTS/cuda_cache" "$RESULTS/hf_cache" "$RESULTS/torch_cache"
export HF_HOME="$RESULTS/hf_cache"
export TORCH_HOME="$RESULTS/torch_cache"
export XDG_CACHE_HOME="$RESULTS/cache"
export PIP_CACHE_DIR="$RESULTS/pip_cache"
export CUDA_CACHE_PATH="$RESULTS/cuda_cache"
export TMPDIR="$RUN_DIR/tmp"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

# Module trees differ between the login node and the A100 nodes, so the
# environment setup is shared and tolerant. See seawulf/_job_env.sh.
. "$REPO/seawulf/_job_env.sh"

if [[ ! -f "$MODEL_PATH/config.json" ]]; then
    echo "ERROR: missing staged model $MODEL_PATH. Run seawulf/stage_model.sh first." >&2
    exit 1
fi

cd "$REPO"
git rev-parse HEAD > "$RUN_DIR/git_commit.txt"
"$PY" -m pip freeze > "$RUN_DIR/python_packages.txt"
# Informational only: torch ships its own CUDA runtime, so a missing
# nvidia-smi on PATH must not abort an otherwise healthy job.
nvidia-smi -q > "$RUN_DIR/nvidia_smi.txt" 2>/dev/null || echo "nvidia-smi unavailable"

"$PY" - <<'PY'
import torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ERROR: PyTorch cannot access an allocated CUDA GPU.")
print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", ".".join(map(str, torch.cuda.get_device_capability(0))))
import bitsandbytes
print("bitsandbytes:", bitsandbytes.__version__)
PY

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

# Each candidate runs in its own process so a stale allocation or a failed
# conversion cannot leak into the next one. A non-zero exit is recorded and
# the sweep continues: a failure report is evidence, not a reason to stop.
for candidate in "${CANDIDATES[@]}"; do
    echo "=== auditing $candidate ==="
    set +e
    "$PY" -m mpvs.cli audit \
        --candidate "$candidate" \
        --model-id "$MODEL_PATH" \
        --device cuda \
        --smoke-inference \
        --output "$RUN_DIR/candidates/$candidate.json"
    status=$?
    set -e
    echo "$candidate exit=$status" >> "$RUN_DIR/candidate_exit_codes.txt"
done

echo "=== grid summary ==="
# summarize exits 4 when acceptance is not met. That is information, not a
# reason to abort before the T4 comparison that explains which candidates
# failed and by how much.
set +e
"$PY" -m mpvs.cli summarize "$RUN_DIR"/candidates/*.json \
    --output "$RUN_DIR/m1-audit-a100-summary.json"
echo "summarize exit=$?"
set -e

echo "=== reproduction check against the accepted T4 audit ==="
# Capture the verdict rather than letting 'set -e' abort before the summary
# below is printed. A mismatch must still leave the run directory intact.
set +e
"$PY" seawulf/verify_against_t4.py \
    --reference seawulf/t4_reference.json \
    --output "$RUN_DIR/t4_reproduction.json" \
    "$RUN_DIR"/candidates/*.json
verify_status=$?
set -e

echo
echo "M1 A100 audit complete: $RUN_DIR"
echo "Summary:      $RUN_DIR/m1-audit-a100-summary.json"
echo "Reproduction: $RUN_DIR/t4_reproduction.json"
exit $verify_status
