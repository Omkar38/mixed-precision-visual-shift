# Shared compute-node environment setup, sourced by every .slurm script.
#
# The login node and the A100 compute nodes do not expose the same module
# tree: `module load python/3.12.0` succeeds on milan and fails on a100-XX
# with "Unable to locate a modulefile". A job that hard-depends on it dies in
# five seconds without touching a GPU.
#
# The venv does not need the module. `python3 -m venv` records an absolute
# path to its base interpreter, that path is on GPFS, and GPFS is mounted on
# the compute nodes. The module only ever set PATH. So: try to load, accept
# failure, then verify the interpreter actually works and fail loudly there
# instead.

# SeaWulf's module machinery reads variables it does not define, so nounset
# has to be relaxed across every module operation.
set +u

if ! type module >/dev/null 2>&1; then
    for _init in /etc/profile.d/modules.sh "${MODULESHOME:-/usr/share/Modules}/init/bash"; do
        if [[ -f "$_init" ]]; then
            # shellcheck disable=SC1090
            . "$_init" 2>/dev/null || true
            break
        fi
    done
fi

if type module >/dev/null 2>&1; then
    for _mod in "${MPVS_PYTHON_MODULE:-python/3.12.0}" python/3.12.0 python/3.11.2 python3 python; do
        if module load "$_mod" 2>/dev/null; then
            echo "module: loaded $_mod"
            break
        fi
    done
    for _mod in "${MPVS_CUDA_MODULE:-cuda121/toolkit/12.1}" cuda121/toolkit/12.1 cuda12 cuda; do
        if module load "$_mod" 2>/dev/null; then
            echo "module: loaded $_mod"
            break
        fi
    done
else
    echo "module: environment modules unavailable on this node; continuing"
fi

set -u

# The venv is the real dependency. torch ships its own CUDA runtime, so a
# missing toolkit module is survivable; a broken interpreter is not.
if [[ ! -x "$PY" ]]; then
    echo "ERROR: missing virtual environment $PY. Run seawulf/setup.sh on the login node." >&2
    exit 1
fi
if ! "$PY" -c 'import sys; print("python:", sys.version.split()[0])'; then
    echo "ERROR: $PY exists but will not run on this compute node." >&2
    echo "The venv's base interpreter may not be visible here. Check:" >&2
    echo "  head -1 $PY" >&2
    echo "  cat ${PY%/bin/python}/pyvenv.cfg" >&2
    exit 1
fi
