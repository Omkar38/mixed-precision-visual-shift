"""CLI parsers for the M3 prediction sweep and the M4 analysis."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from mpvs.data.manifests import write_json_atomic


def add_run_parsers(subparsers: argparse._SubParsersAction) -> None:
    run = subparsers.add_parser(
        "m3-run", help="generate and cache answers for one audited candidate"
    )
    run.add_argument("--candidate", required=True)
    run.add_argument("--variants", type=Path, required=True)
    run.add_argument("--image-root", type=Path, required=True)
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--model-id", default=None, help="local staged path or hub id")
    run.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run.add_argument("--limit", type=int, default=None, help="stop after N uncached variants")
    run.add_argument("--splits", default=None, help="comma-separated split filter")
    run.add_argument("--summary", type=Path, default=None)
    run.set_defaults(func=run_predictions)

    analyze = subparsers.add_parser(
        "m4-analyze", help="select under caps and report delta with uncertainty"
    )
    analyze.add_argument("--cache", type=Path, required=True)
    analyze.add_argument("--audit-summary", type=Path, required=True)
    analyze.add_argument("--caps", default=None, help="comma-separated byte caps")
    analyze.add_argument("--seed", type=int, default=590)
    analyze.add_argument("--resamples", type=int, default=2000)
    analyze.add_argument("--stability-resamples", type=int, default=500)
    analyze.add_argument("--target-kind", required=True)
    analyze.add_argument("--target-severity-id", required=True)
    analyze.add_argument("--output", type=Path, required=True)
    analyze.set_defaults(func=run_analysis)


def run_predictions(args: argparse.Namespace) -> int:
    from mpvs.cache import PredictionCache
    from mpvs.inference import (
        generate_answer,
        load_variants,
        preprocessing_runtime_signature,
        run_candidate,
        throughput_summary,
    )
    from mpvs.data.manifests import sha256_file
    from mpvs.model import ModelSpec, load_candidate, resolve_device
    from mpvs.prompting import EvaluationSpec
    from mpvs.quantization import audit_modules, effective_signature, requested_candidates

    candidates = {candidate.id: candidate for candidate in requested_candidates()}
    if args.candidate not in candidates:
        print(
            f"ERROR: unknown candidate {args.candidate!r}. "
            f"Expected one of: {', '.join(sorted(candidates))}",
            flush=True,
        )
        return 2
    candidate = candidates[args.candidate]

    variants = load_variants(args.variants)
    if args.splits:
        wanted = {s.strip() for s in args.splits.split(",") if s.strip()}
        variants = [v for v in variants if v.assigned.split in wanted]
    if not variants:
        print("ERROR: no variants selected", flush=True)
        return 2

    spec = ModelSpec(device=args.device)
    if args.model_id:
        spec = ModelSpec(model_id=args.model_id, device=args.device)

    device = resolve_device(spec.device)
    print(f"Loading {candidate.id} on {device}", flush=True)
    load_started = time.perf_counter()
    model, processor, device, policy = load_candidate(spec, candidate)
    load_seconds = time.perf_counter() - load_started
    print(f"Loaded in {load_seconds:.1f}s", flush=True)

    # The cache key must carry the realized quantization state, not the request.
    signature = effective_signature(audit_modules(model))
    evaluation = EvaluationSpec()
    manifest_sha256 = sha256_file(args.variants)
    runtime_signature = preprocessing_runtime_signature()
    cache = PredictionCache(args.cache)
    if cache.truncated_lines:
        print(
            f"Recovered cache: dropped {cache.truncated_lines} torn trailing line(s)",
            flush=True,
        )
    print(f"Cache holds {len(cache)} answers before this run", flush=True)

    started = time.perf_counter()
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    counters = run_candidate(
        variants=variants,
        image_root=args.image_root,
        cache=cache,
        candidate_id=candidate.id,
        effective_signature=signature,
        model_spec={
            "model_id": spec.model_id,
            "model_revision": spec.model_revision,
            "processor_revision": spec.processor_revision,
        },
        evaluation=evaluation,
        generate=lambda image, question: generate_answer(
            model, processor, device, image, question, evaluation
        ),
        max_generated=args.limit,
        manifest_sha256=manifest_sha256,
        runtime_signature=runtime_signature,
    )
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    wall = time.perf_counter() - started

    summary: dict[str, Any] = {
        "schema_version": 1,
        "candidate": candidate.to_dict(),
        "effective_configuration_signature": signature,
        "quantization_policy": policy,
        "device": device,
        "model": spec.to_dict(),
        "evaluation": evaluation.to_dict(),
        "evaluation_signature": evaluation.signature,
        "variants_file": str(args.variants),
        "variants_sha256": manifest_sha256,
        "runtime_signature": runtime_signature,
        "cache": str(args.cache),
        "load_seconds": load_seconds,
        "throughput": throughput_summary(counters, wall),
        "inference_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated() if device.startswith("cuda") else None
        ),
        "inference_peak_reserved_bytes": (
            torch.cuda.max_memory_reserved() if device.startswith("cuda") else None
        ),
    }
    print(json.dumps(summary["throughput"], indent=2), flush=True)
    if args.summary:
        write_json_atomic(args.summary, summary)

    # Infrastructure failures are reported, never silently tolerated.
    return 1 if counters.failed else 0


def run_analysis(args: argparse.Namespace) -> int:
    from mpvs.analysis import analyze

    caps = None
    if args.caps:
        caps = [int(value.strip()) for value in args.caps.split(",") if value.strip()]

    report = analyze(
        args.cache,
        args.audit_summary,
        caps=caps,
        seed=args.seed,
        resamples=args.resamples,
        stability_resamples=args.stability_resamples,
        target_kind=args.target_kind,
        target_severity_id=args.target_severity_id,
    )
    write_json_atomic(args.output, report)

    coverage = report["coverage"]
    print(f"Candidates: {len(report['candidates'])}")
    print(f"Shared variants: {coverage['shared_variants']} | complete: {coverage['complete']}")
    if not coverage["complete"]:
        print("WARNING: " + report.get("warning", ""))
    for cap in report["caps"]:
        primary = cap["primary"]
        interval = cap["primary_interval"]
        print(
            f"\ncap {cap['cap_bytes']:,} "
            f"({len(cap['eligible_candidates'])} eligible)"
        )
        print(
            f"  clean -> {primary['source_selected_candidate']} | "
            f"target -> {primary['target_selected_candidate']}"
        )
        print(
            f"  delta = {primary['delta_percentage_points']:+.2f} pp "
            f"[{interval['ci_low']:+.2f}, {interval['ci_high']:+.2f}] "
            f"(n={primary['test_n']})"
        )
    print(f"\nWrote {args.output}")
    return 0
