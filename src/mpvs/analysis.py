"""M4 driver: read a prediction cache, select, and report Δ with uncertainty."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from mpvs.bootstrap import accuracy_interval, paired_delta_interval, selection_stability
from mpvs.metrics import score
from mpvs.selection import (
    Candidate,
    Selection,
    delta_percentage_points,
    eligible_candidates,
    select_at_cap,
)

MIXTURE_FRACTIONS = (0.25, 0.50, 0.75)


def load_cache_rows(path: Path) -> list[dict[str, Any]]:
    """Read one cache file, or every `*.jsonl` in a cache directory.

    The sweep writes one file per candidate rather than sharing a single file.
    Eight array tasks appending concurrently to one file on a parallel
    filesystem is not a safe assumption: an append larger than the atomic write
    size can interleave with another node's and corrupt both lines. Per-
    candidate files remove the shared writer entirely.
    """
    from mpvs.cache import PredictionCache

    path = Path(path)
    if path.is_dir():
        rows: list[dict[str, Any]] = []
        for shard in sorted(path.glob("*.jsonl")):
            rows.extend(PredictionCache(shard).read_all())
        if not rows:
            raise ValueError(f"no cache shards with any rows under {path}")
        return rows
    return list(PredictionCache(path).read_all())


def rows_by_candidate(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        candidate_id = row.get("key_fields", {}).get("candidate_id")
        if candidate_id:
            buckets.setdefault(candidate_id, []).append(row)
    return buckets


def candidates_from_summary(summary: dict[str, Any]) -> list[Candidate]:
    """Build the candidate list from an M1 audit summary's measured bytes."""
    from mpvs.quantization import requested_candidates

    weights: dict[str, int] = summary["candidate_weight_bytes"]
    frozen_order = {candidate.id: index for index, candidate in enumerate(requested_candidates())}
    unknown_start = len(frozen_order)
    ordered = sorted(
        weights.items(),
        key=lambda kv: (frozen_order.get(kv[0], unknown_start), kv[0]),
    )
    return [
        Candidate(
            candidate_id=cid,
            weight_bytes=int(b),
            order_index=frozen_order.get(cid, unknown_start + i),
        )
        for i, (cid, b) in enumerate(ordered)
    ]


def coverage_report(
    by_candidate: dict[str, list[dict[str, Any]]], candidates: Sequence[Candidate]
) -> dict[str, Any]:
    """Every candidate must have the same rows, or comparisons are not paired."""
    counts = {c.candidate_id: len(by_candidate.get(c.candidate_id, [])) for c in candidates}
    variant_sets = {
        c.candidate_id: {r["variant_id"] for r in by_candidate.get(c.candidate_id, [])}
        for c in candidates
    }
    present = [s for s in variant_sets.values() if s]
    shared = set.intersection(*present) if present else set()
    union = set.union(*present) if present else set()
    return {
        "rows_per_candidate": counts,
        "shared_variants": len(shared),
        "union_variants": len(union),
        "complete": bool(union) and all(s == union for s in variant_sets.values()),
        "missing_by_candidate": {
            cid: sorted(union - s)[:20] for cid, s in variant_sets.items() if s != union
        },
    }


def analyze_cap(
    by_candidate: dict[str, list[dict[str, Any]]],
    candidates: Sequence[Candidate],
    cap_bytes: int,
    *,
    seed: int,
    resamples: int,
    stability_resamples: int,
    target_kind: str,
    target_severity_id: str,
) -> dict[str, Any] | None:
    """Full analysis at one cap: selections, Δ, intervals, stability."""
    eligible = eligible_candidates(candidates, cap_bytes)
    if len(eligible) < 2:
        return None

    selections: dict[str, Selection] = {}
    for strategy, fraction in [("clean", None), ("target", None)] + [
        ("mixed", f) for f in MIXTURE_FRACTIONS
    ]:
        selection = select_at_cap(
            by_candidate,
            candidates,
            cap_bytes,
            strategy,
            seed=seed,
            target_fraction=fraction,
            target_kind=target_kind,
            target_severity_id=target_severity_id,
        )
        if selection is not None:
            selections[selection.strategy] = selection

    if "clean" not in selections or "target" not in selections:
        return None

    source = selections["clean"].candidate_id
    target = selections["target"].candidate_id

    result: dict[str, Any] = {
        "cap_bytes": cap_bytes,
        "target_kind": target_kind,
        "target_severity_id": target_severity_id,
        "eligible_candidates": [c.to_dict() for c in eligible],
        "selections": {k: v.to_dict() for k, v in selections.items()},
        "primary": delta_percentage_points(
            by_candidate, target, source, target_kind, target_severity_id
        ),
    }

    # A degenerate Δ (both strategies chose the same configuration) is a real
    # outcome: it means clean selection cost nothing at this cap. The interval
    # is then exactly zero and bootstrapping it would be meaningless.
    if source == target:
        result["primary_interval"] = {
            "point_estimate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "confidence_level": 0.95,
            "resamples": 0,
            "width": 0.0,
            "excludes_zero": False,
            "note": "clean and target selection chose the same configuration",
        }
    else:
        result["primary_interval"] = paired_delta_interval(
            by_candidate,
            target,
            source,
            resamples=resamples,
            seed=seed,
            target_kind=target_kind,
            target_severity_id=target_severity_id,
        ).to_dict()

    # Mixtures against the same source baseline.
    result["mixtures"] = {}
    for fraction in MIXTURE_FRACTIONS:
        name = f"mixed-{int(fraction * 100)}"
        if name not in selections:
            continue
        mixed = selections[name].candidate_id
        entry = delta_percentage_points(
            by_candidate, mixed, source, target_kind, target_severity_id
        )
        if mixed != source:
            entry["interval"] = paired_delta_interval(
                by_candidate,
                mixed,
                source,
                resamples=resamples,
                seed=seed,
                target_kind=target_kind,
                target_severity_id=target_severity_id,
            ).to_dict()
        result["mixtures"][name] = entry

    result["stability"] = {
        strategy: selection_stability(
            by_candidate,
            candidates,
            cap_bytes,
            "mixed" if strategy.startswith("mixed") else strategy,
            target_fraction=(int(strategy.split("-")[1]) / 100.0) if "-" in strategy else None,
            resamples=stability_resamples,
            seed=seed,
            target_kind=target_kind,
            target_severity_id=target_severity_id,
        )
        for strategy in selections
    }

    result["per_candidate_test_scores"] = {
        c.candidate_id: score(
            [
                r
                for r in by_candidate.get(c.candidate_id, [])
                if r.get("split") == "test"
                and r.get("corruption_kind") == target_kind
                and r.get("corruption_severity_id") == target_severity_id
            ]
        ).to_dict()
        for c in eligible
    }
    return result


def analyze(
    cache_path: Path,
    summary_path: Path,
    *,
    caps: Sequence[int] | None = None,
    seed: int = 590,
    resamples: int = 2000,
    stability_resamples: int = 500,
    target_kind: str,
    target_severity_id: str,
) -> dict[str, Any]:
    import json

    rows = load_cache_rows(cache_path)
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    candidates = candidates_from_summary(summary)
    by_candidate = rows_by_candidate(rows)

    if caps is None:
        from mpvs.selection import feasible_caps

        caps = feasible_caps(candidates, minimum=2)

    report: dict[str, Any] = {
        "schema_version": 1,
        "cache": str(cache_path),
        "audit_summary": str(summary_path),
        "seed": seed,
        "bootstrap_resamples": resamples,
        "stability_resamples": stability_resamples,
        "target_kind": target_kind,
        "target_severity_id": target_severity_id,
        "candidates": [c.to_dict() for c in candidates],
        "coverage": coverage_report(by_candidate, candidates),
        "overall_scores": {
            cid: score(rows_).to_dict() for cid, rows_ in sorted(by_candidate.items())
        },
        "caps": [],
    }

    if not report["coverage"]["complete"]:
        raise ValueError(
            "candidates do not cover an identical variant set; finish the sweep "
            "before running paired analysis"
        )

    for cap in caps:
        analysis = analyze_cap(
            by_candidate,
            candidates,
            cap,
            seed=seed,
            resamples=resamples,
            stability_resamples=stability_resamples,
            target_kind=target_kind,
            target_severity_id=target_severity_id,
        )
        if analysis is not None:
            report["caps"].append(analysis)
    return report
