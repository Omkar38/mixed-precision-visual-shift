#!/usr/bin/env bash
# Unpack the private data drop into scratch, verify it, and expand the variant
# manifests the sweep consumes. Run on the login node, once.
#
# The drop is the Drive export:
#   mixed-precision-visual-shift-<timestamp>.zip
# containing artifacts/, celeba/img_align_celeba.zip and pope-coco/.
#
# Nothing here is ever committed. CelebA stays under the research-use
# agreement: keep it in your own scratch and do not widen its permissions.
set -euo pipefail

ROOT="${SCRATCH_ROOT:-/gpfs/scratch/$USER}"
RESULTS="$ROOT/results"
REPO="$ROOT/mixed-precision-visual-shift"
PRIVATE="$ROOT/private"
PY="$RESULTS/venv/bin/python"

DROP="${MPVS_DATA_ZIP:?set MPVS_DATA_ZIP to the downloaded data zip}"
HASH_LIMIT="${MPVS_HASH_LIMIT:-0}"   # 0 = verify every distinct image

[[ -x "$PY" ]] || { echo "ERROR: run seawulf/setup.sh first" >&2; exit 1; }
[[ -f "$DROP" ]] || { echo "ERROR: no data zip at $DROP" >&2; exit 1; }

mkdir -p "$PRIVATE"
chmod 700 "$PRIVATE"

echo "=== 1. unpacking the drop ==="
unzip -q -o "$DROP" -d "$PRIVATE/drop"
BASE="$PRIVATE/drop/mixed-precision-visual-shift"
[[ -d "$BASE/artifacts" ]] || { echo "ERROR: no artifacts/ inside the zip" >&2; exit 1; }

echo "=== 2. unpacking CelebA images ==="
# image_relpath in the manifests is a bare filename, but the archive nests the
# files under img_align_celeba/. The image root must therefore be that inner
# directory, not its parent. verify_data.py below enforces this.
if [[ ! -d "$PRIVATE/celeba/img_align_celeba" ]]; then
    mkdir -p "$PRIVATE/celeba"
    unzip -q -o "$BASE/celeba/img_align_celeba.zip" -d "$PRIVATE/celeba"
fi
CELEBA_IMAGES="$PRIVATE/celeba/img_align_celeba"
echo "    $(find "$CELEBA_IMAGES" -name '*.jpg' | wc -l) CelebA images"

echo "=== 3. locating COCO images ==="
POPE_IMAGES="$BASE/pope-coco/coco-val2014"
[[ -d "$POPE_IMAGES" ]] || { echo "ERROR: no COCO images at $POPE_IMAGES" >&2; exit 1; }
echo "    $(find "$POPE_IMAGES" -name '*.jpg' | wc -l) COCO images"

ART="$BASE/artifacts"
cd "$REPO"

echo
echo "=== 4. verifying CelebA against recorded checksums ==="
"$PY" seawulf/verify_data.py --image-root "$CELEBA_IMAGES" --limit "$HASH_LIMIT" \
    "$ART/celeba-core-v1/splits/development.jsonl" \
    "$ART/celeba-core-v1/splits/test.jsonl"

echo
echo "=== 5. verifying POPE-COCO against recorded checksums ==="
"$PY" seawulf/verify_data.py --image-root "$POPE_IMAGES" --limit "$HASH_LIMIT" \
    "$ART/pope-core-v1/splits/development.jsonl" \
    "$ART/pope-core-v1/splits/test.jsonl"

echo
echo "=== 6. expanding variant manifests ==="
VARIANTS="$PRIVATE/variants"
mkdir -p "$VARIANTS"

expand () {
    local dataset="$1" split="$2" corruptions="$3"
    "$PY" -m mpvs.cli m2-expand-variants \
        --input "$ART/$dataset/splits/$split.jsonl" \
        --corruptions "$corruptions" \
        --output "$VARIANTS/$dataset-$split.jsonl" > "$VARIANTS/$dataset-$split.expand.json"
    echo "    $dataset $split: $(wc -l < "$VARIANTS/$dataset-$split.jsonl") variants"
}

expand celeba-core-v1 development "$ART/celeba-core-v1/celeba-corruptions-v1.json"
expand celeba-core-v1 test        "$ART/celeba-core-v1/celeba-corruptions-v1.json"
expand pope-core-v1   development "$ART/pope-core-v1/pope-corruptions-v1.json"
expand pope-core-v1   test        "$ART/pope-core-v1/pope-corruptions-v1.json"

# The sweep runs development and test together so one pass fills both.
cat "$VARIANTS/celeba-core-v1-development.jsonl" "$VARIANTS/celeba-core-v1-test.jsonl" \
    > "$VARIANTS/celeba-core-v1-all.jsonl"
cat "$VARIANTS/pope-core-v1-development.jsonl" "$VARIANTS/pope-core-v1-test.jsonl" \
    > "$VARIANTS/pope-core-v1-all.jsonl"

echo
echo "=== staged ==="
printf '%-26s %s\n' "CelebA variants:" "$VARIANTS/celeba-core-v1-all.jsonl ($(wc -l < "$VARIANTS/celeba-core-v1-all.jsonl"))"
printf '%-26s %s\n' "CelebA images:"   "$CELEBA_IMAGES"
printf '%-26s %s\n' "POPE variants:"   "$VARIANTS/pope-core-v1-all.jsonl ($(wc -l < "$VARIANTS/pope-core-v1-all.jsonl"))"
printf '%-26s %s\n' "POPE images:"     "$POPE_IMAGES"

cat > "$PRIVATE/env.sh" <<ENVEOF
# Source this before submitting a sweep: . $PRIVATE/env.sh
export MPVS_CELEBA_VARIANTS=$VARIANTS/celeba-core-v1-all.jsonl
export MPVS_CELEBA_IMAGES=$CELEBA_IMAGES
export MPVS_POPE_VARIANTS=$VARIANTS/pope-core-v1-all.jsonl
export MPVS_POPE_IMAGES=$POPE_IMAGES
# Default the sweep to CelebA, which is the fully frozen domain.
export MPVS_VARIANTS=\$MPVS_CELEBA_VARIANTS
export MPVS_IMAGE_ROOT=\$MPVS_CELEBA_IMAGES
export MPVS_SWEEP_ID=celeba-core-v1
ENVEOF

echo
echo "Wrote $PRIVATE/env.sh"
echo "Next: . $PRIVATE/env.sh && sbatch seawulf/m3_pilot_a100.slurm"
