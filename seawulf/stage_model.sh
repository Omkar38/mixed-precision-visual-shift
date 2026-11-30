#!/usr/bin/env bash
# Download the pinned SmolVLM2 checkpoint into scratch/results BEFORE the GPU
# job. About 4.5 GB. Do not run on a compute node: the batch jobs deliberately
# load with HF_HUB_OFFLINE=1 and will not reach the network.
set -euo pipefail

ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
PY="$RESULTS/venv/bin/python"
MODEL_ID="HuggingFaceTB/SmolVLM2-2.2B-Instruct"
MODEL_REVISION="482adb537c021c86670beed01cd58990d01e72e4"
MODEL_DIR="$RESULTS/models/SmolVLM2-2.2B-Instruct"

if [[ ! -x "$PY" ]]; then
    echo "ERROR: run seawulf/setup.sh first." >&2
    exit 1
fi

mkdir -p "$RESULTS/models" "$RESULTS/hf_cache"
export HF_HOME="$RESULTS/hf_cache"
export XDG_CACHE_HOME="$RESULTS/cache"

# The revision is pinned, not a moving branch. Every reported number must come
# from this exact checkpoint, so the staged copy is verified against it.
"$PY" - "$MODEL_ID" "$MODEL_REVISION" "$MODEL_DIR" "$RESULTS" <<'PY'
import json
import pathlib
import sys
from huggingface_hub import snapshot_download

model_id, revision, model_dir, results = sys.argv[1:]
dest = pathlib.Path(model_dir)
dest.mkdir(parents=True, exist_ok=True)
local_path = snapshot_download(repo_id=model_id, revision=revision, local_dir=str(dest))

config = dest / "config.json"
if not config.is_file():
    raise RuntimeError(f"Staged model is missing config.json at {dest}")
weights = sorted(p.name for p in dest.glob("*.safetensors"))
if not weights:
    raise RuntimeError(f"Staged model has no .safetensors weights at {dest}")

manifest = {
    "source_model_id": model_id,
    "pinned_revision": revision,
    "local_model_dir": str(dest),
    "resolved_snapshot_path": str(local_path),
    "weight_files": weights,
    "note": (
        "Batch jobs load this directory offline. Any result must be attributed "
        "to this revision; do not substitute a different checkpoint silently."
    ),
}
(pathlib.Path(results) / "mpvs_model_source.json").write_text(
    json.dumps(manifest, indent=2) + "\n"
)
print("Model staged:", dest)
print("Weight files:", ", ".join(weights))
PY

echo
echo "Next: mkdir -p $RESULTS && sbatch seawulf/m1_audit_a100.slurm"
