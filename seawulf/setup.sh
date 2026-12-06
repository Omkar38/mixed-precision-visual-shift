#!/usr/bin/env bash
# Prepare the MPVS Python environment on SeaWulf's MILAN login node.
# All installed packages and caches remain under $SCRATCH_ROOT/results.
set -euo pipefail

# Defaults to the invoking user's scratch. Override SCRATCH_ROOT to relocate.
ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
REPO="$ROOT/mixed-precision-visual-shift"
VENV="$RESULTS/venv"

mkdir -p "$RESULTS/pip_cache" "$RESULTS/hf_cache" "$RESULTS/torch_cache" \
         "$RESULTS/tmp" "$RESULTS/cache"
export PIP_CACHE_DIR="$RESULTS/pip_cache"
export HF_HOME="$RESULTS/hf_cache"
export TORCH_HOME="$RESULTS/torch_cache"
export TMPDIR="$RESULTS/tmp"
export XDG_CACHE_HOME="$RESULTS/cache"

# 'module' is a shell function supplied by the login profile, so it vanishes
# when this script is run non-interactively. Bootstrap it rather than failing
# with "module: command not found".
if ! type module >/dev/null 2>&1; then
    for init in /etc/profile.d/modules.sh "${MODULESHOME:-/usr/share/Modules}/init/bash"; do
        if [[ -f "$init" ]]; then
            # SeaWulf's module init reads ENABLE_LMOD without defining it,
            # which is fatal under 'set -u'. Relax nounset across the source.
            set +u
            # shellcheck disable=SC1090
            . "$init"
            set -u
            break
        fi
    done
fi
if ! type module >/dev/null 2>&1; then
    echo "ERROR: environment modules unavailable; cannot select a Python." >&2
    exit 1
fi

if [[ ! -f "$REPO/pyproject.toml" ]]; then
    echo "ERROR: clone the project into $REPO first." >&2
    exit 1
fi

# python/3.11.2 on Milan is built WITHOUT the ssl module, so pip cannot reach
# PyPI under it. python/3.12.0 works. Keep this module identical here and in
# the batch scripts, or the venv will not match the job.
set +u
module load python/3.12.0
set -u

python3 --version
python3 -c 'import ssl; print("ssl:", ssl.OPENSSL_VERSION)'
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip wheel setuptools

# Transformers is pinned at 4.52.4 because 5.x fails SmolVLM image-token
# merging; this was found by testing, not by reading release notes.
#
# torch must be >= 2.5. transformers 4.52.4 sets ALL_PARALLEL_STYLES to None
# unless `is_torch_greater_or_equal("2.5")`, and then post_init does
# `if v not in ALL_PARALLEL_STYLES` for any model carrying a tp plan. Llama
# carries one, so every SmolVLM load under torch 2.4.1 died with
# "TypeError: argument of type 'NoneType' is not iterable".
#
# bitsandbytes is pinned to the version used for the accepted T4 audit so the
# NF4 metadata layout, and therefore every measured memory cap, stays
# identical.
"$VENV/bin/python" -m pip install \
    --extra-index-url https://download.pytorch.org/whl/cu121 \
    "torch==2.5.1" \
    "transformers==4.52.4" \
    "accelerate==1.15.0" \
    "bitsandbytes==0.50.2" \
    "huggingface_hub>=0.25" \
    "pillow" "numpy" "scipy" "num2words==0.5.14" "sentencepiece==0.2.2" \
    "pytest"

"$VENV/bin/python" -m pip install -e "$REPO"

cd "$REPO"
PYTHONPATH="$REPO/src" "$VENV/bin/python" -m pytest -q
"$VENV/bin/python" -m pip freeze > "$RESULTS/mpvs_setup_packages.txt"

# bitsandbytes only reports its CUDA state once imported; a login node may have
# no GPU, so an import failure here is fatal but "no GPU visible" is expected.
"$VENV/bin/python" - <<'PY'
import torch
print("torch:", torch.__version__, "| built for CUDA:", torch.version.cuda)
import transformers, bitsandbytes
print("transformers:", transformers.__version__)
print("bitsandbytes:", bitsandbytes.__version__)
print("CUDA visible here:", torch.cuda.is_available(), "(False is normal on a login node)")
PY

echo
echo "Setup complete. Python: $VENV/bin/python"
echo "All generated files/caches: $RESULTS"
echo "Next: bash $REPO/seawulf/stage_model.sh"
