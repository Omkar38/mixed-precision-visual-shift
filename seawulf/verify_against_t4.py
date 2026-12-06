#!/usr/bin/env python3
"""Compare an A100 candidate audit against the accepted T4 reference.

NF4 is data-free, so a candidate's stored weight bytes are a deterministic
function of the checkpoint and the quantizer policy. They must not depend on
which GPU built the model. If a byte count differs, something in the
environment changed the quantization (a different bitsandbytes version, double
quantization silently enabled, a different module exception list) and the
measured memory caps are no longer the audited ones.

Peak reserved memory is deliberately NOT compared: it is a CUDA allocator
measurement and is expected to differ between a T4 and an A100.

Exit status 0 means every requested candidate reproduced exactly.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any


def load_reports(paths: list[pathlib.Path]) -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        candidate_id = report["requested_candidate"]["id"]
        if candidate_id in reports:
            raise SystemExit(f"ERROR: candidate {candidate_id} appears twice")
        reports[candidate_id] = report
    return reports


def check_policy(report: dict[str, Any], reference: dict[str, Any]) -> list[str]:
    """The quantizer policy must match the audited one, or caps are not comparable."""
    want = reference["quantizer"]
    policy = report.get("quantization_policy") or {}
    blob = json.dumps(policy).lower()
    problems = []
    if want["double_quantization"] is False and '"double_quant": true' in blob.replace(
        "use_double_quant", "double_quant"
    ):
        problems.append("double quantization appears to be enabled; the audit had it off")
    return problems


def allocation_offenders(coverage: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return nested component mismatches and top-level unclassified modules."""
    mismatched = [
        name
        for details in (coverage.get("components") or {}).values()
        for name in (details.get("mismatched_modules") or [])
    ]
    unclassified = list(coverage.get("unclassified_quantized_modules") or [])
    return mismatched, unclassified


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("inputs", nargs="+", type=pathlib.Path)
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    expected: dict[str, int] = reference["total_weight_bytes"]
    reports = load_reports(args.inputs)

    rows: list[dict[str, Any]] = []
    failures: list[str] = []

    for candidate_id, want in sorted(expected.items(), key=lambda kv: kv[1]):
        report = reports.get(candidate_id)
        if report is None:
            failures.append(f"{candidate_id}: no audit report produced")
            rows.append({"candidate": candidate_id, "expected_bytes": want, "status": "missing"})
            continue

        memory = report.get("memory") or {}
        got = memory.get("total_weight_storage_bytes")
        coverage = report.get("allocation_audit") or {}

        row = {
            "candidate": candidate_id,
            "expected_bytes": want,
            "observed_bytes": got,
            "delta_bytes": None if got is None else got - want,
            "load_status": report.get("load_status"),
            "configuration_status": report.get("configuration_status"),
            "inference_status": report.get("inference_status"),
            "supported": report.get("supported"),
            "peak_reserved_bytes": report.get("load_peak_reserved_bytes"),
        }
        rows.append(row)

        if report.get("load_status") != "success":
            failures.append(
                f"{candidate_id}: load_status={report.get('load_status')} "
                f"({report.get('failure_reason')})"
            )
        if report.get("supported") is not True:
            failures.append(f"{candidate_id}: realized allocation did not match the request")
        mismatched, unclassified = allocation_offenders(coverage)
        if mismatched:
            failures.append(
                f"{candidate_id}: {len(mismatched)} entries in mismatched_modules"
            )
        if unclassified:
            failures.append(
                f"{candidate_id}: {len(unclassified)} entries in "
                "unclassified_quantized_modules"
            )
        if got is None:
            failures.append(f"{candidate_id}: memory.total_weight_storage_bytes missing")
        elif got != want:
            failures.append(
                f"{candidate_id}: weight bytes {got:,} != audited {want:,} "
                f"(delta {got - want:+,})"
            )
        failures.extend(f"{candidate_id}: {p}" for p in check_policy(report, reference))

    width = max(len(r["candidate"]) for r in rows)
    print(f"{'candidate':<{width}}  {'audited (T4)':>15}  {'observed':>15}  {'delta':>8}")
    print("-" * (width + 44))
    for row in rows:
        got = row.get("observed_bytes")
        delta = row.get("delta_bytes")
        print(
            f"{row['candidate']:<{width}}  "
            f"{row.get('expected_bytes', 0):>15,}  "
            f"{'-' if got is None else format(got, ','):>15}  "
            f"{'-' if delta is None else format(delta, '+,'):>8}"
        )

    verdict = {
        "reference": str(args.reference),
        "reference_source_commit": reference.get("source_commit"),
        "candidates_expected": len(expected),
        "candidates_observed": len(reports),
        "rows": rows,
        "failures": failures,
        "reproduced": not failures,
    }
    if args.output:
        args.output.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")

    print()
    if failures:
        print(f"FAILED: {len(failures)} problem(s)")
        for item in failures:
            print(f"  - {item}")
        print()
        print(
            "Weight storage must not depend on the GPU. Investigate the environment\n"
            "(bitsandbytes version, double-quantization flag, module exception list)\n"
            "before running any evaluation. Do not re-freeze caps from these numbers."
        )
        return 1

    print(f"OK: all {len(expected)} candidates reproduced the audited byte counts exactly.")
    print("Component control is confirmed on this hardware; the measured caps still hold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
