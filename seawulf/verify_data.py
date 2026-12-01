#!/usr/bin/env python3
"""Verify staged images against a split manifest before any GPU time is spent.

Every normalized record carries the SHA-256 of its source image. A wrong image
root does not crash: it produces confident answers about the wrong picture, or
silently skips records. Both are worse than a hard failure, so this check runs
first and refuses to pass on a mismatch.

Exit status 0 means every referenced image exists and hashes correctly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import Any


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=pathlib.Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="hash only the first N images")
    parser.add_argument("manifests", nargs="+", type=pathlib.Path)
    args = parser.parse_args()

    if not args.image_root.is_dir():
        print(f"FAIL: image root is not a directory: {args.image_root}")
        return 1

    # One image is referenced by several questions; hash each file once.
    wanted: dict[str, str] = {}
    rows_total = 0
    for manifest in args.manifests:
        rows = read_jsonl(manifest)
        rows_total += len(rows)
        for row in rows:
            relpath = row["image_relpath"]
            digest = row.get("source_image_sha256")
            if digest is None:
                print(f"FAIL: {manifest}: record {row.get('question_id')} has no checksum")
                return 1
            previous = wanted.setdefault(relpath, digest)
            if previous != digest:
                print(f"FAIL: {relpath} carries two different checksums across manifests")
                return 1

    print(f"manifests: {len(args.manifests)} | records: {rows_total:,} | distinct images: {len(wanted):,}")
    print(f"image root: {args.image_root}")

    ordered = sorted(wanted.items())
    if args.limit:
        ordered = ordered[: args.limit]
        print(f"hashing the first {len(ordered):,} images only (--limit)")

    missing: list[str] = []
    mismatched: list[str] = []
    for index, (relpath, expected) in enumerate(ordered, start=1):
        path = args.image_root / relpath
        if not path.is_file():
            missing.append(relpath)
            continue
        if sha256_file(path) != expected:
            mismatched.append(relpath)
        if index % 500 == 0:
            print(f"  checked {index:,}/{len(ordered):,}")

    if missing:
        print(f"\nFAIL: {len(missing)} referenced image(s) not found under the image root.")
        for item in missing[:10]:
            print(f"  missing: {item}")
        print(
            "\nThe image root must be the directory that directly contains these files.\n"
            "For CelebA that is the extracted 'img_align_celeba' folder itself, not its parent."
        )
        return 1
    if mismatched:
        print(f"\nFAIL: {len(mismatched)} image(s) do not match their recorded checksum.")
        for item in mismatched[:10]:
            print(f"  mismatch: {item}")
        print("\nThe staged images are not the ones the manifests were built from.")
        return 1

    print(f"\nOK: all {len(ordered):,} checked images exist and match their recorded checksums.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
