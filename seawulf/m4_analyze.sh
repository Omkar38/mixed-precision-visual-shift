#!/usr/bin/env bash
# M4 analysis. CPU only and fast, so it runs on the login node rather than
# queueing for a GPU it does not need.
set -euo pipefail

ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
REPO="$ROOT/mixed-precision-visual-shift"
PY="$RESULTS/venv/bin/python"

SWEEP_ID="${MPVS_SWEEP_ID:-celeba-core-v1}"
CACHE="$RESULTS/cache/$SWEEP_ID"
SUMMARY="${MPVS_AUDIT_SUMMARY:?set MPVS_AUDIT_SUMMARY to the m1 audit summary json}"
# The caps that vary vision and backbone precision. The smallest feasible cap
# is deliberately excluded: its two candidates differ only in the connector,
# which is 0.9% of the weights, so it is a weak scientific comparison.
CAPS="${MPVS_CAPS:-2178324832,3902666464}"
TARGET_KIND="${MPVS_TARGET_KIND:?set MPVS_TARGET_KIND (for example darkness)}"
TARGET_SEVERITY_ID="${MPVS_TARGET_SEVERITY_ID:?set MPVS_TARGET_SEVERITY_ID (for example dark-1)}"
TARGET_ID="${TARGET_KIND}--${TARGET_SEVERITY_ID}"
OUT_DIR="$RESULTS/analysis_$SWEEP_ID/$TARGET_ID"

[[ -x "$PY" ]] || { echo "ERROR: run seawulf/setup.sh first" >&2; exit 1; }
[[ -d "$CACHE" ]] || { echo "ERROR: no prediction cache directory at $CACHE" >&2; exit 1; }
[[ -f "$SUMMARY" ]] || { echo "ERROR: no audit summary at $SUMMARY" >&2; exit 1; }

mkdir -p "$OUT_DIR"
cd "$REPO"

echo "cache:   $CACHE  ($(cat "$CACHE"/*.jsonl | wc -l) answers across $(ls "$CACHE"/*.jsonl | wc -l) shards)"
echo "caps:    $CAPS"
echo "target:  $TARGET_KIND / $TARGET_SEVERITY_ID"
echo

"$PY" -m mpvs.cli m4-analyze \
    --cache "$CACHE" \
    --audit-summary "$SUMMARY" \
    --caps "$CAPS" \
    --target-kind "$TARGET_KIND" \
    --target-severity-id "$TARGET_SEVERITY_ID" \
    --seed 590 \
    --resamples 2000 \
    --stability-resamples 500 \
    --output "$OUT_DIR/analysis.json"

cat "$CACHE"/*.jsonl > "$OUT_DIR/predictions.jsonl"
git rev-parse HEAD > "$OUT_DIR/git_commit.txt"
"$PY" -m pip freeze > "$OUT_DIR/python_packages.txt"

echo
echo "Condition-specific analysis written to $OUT_DIR/analysis.json"
echo "Every reported number traces back to $OUT_DIR/predictions.jsonl"
