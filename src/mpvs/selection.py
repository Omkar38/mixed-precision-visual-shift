"""M4 configuration selection under measured weight-memory caps.

The selector reads development rows only. It is structurally incapable of
reading test accuracy: `select_at_cap` filters to `split == "development"`
before scoring, and `Δ` is computed by a separate function that takes the
already-chosen candidates. Enforcing this in code rather than by discipline is
the point.

Mixture construction assigns whole image groups to either the clean or the
target condition. It never duplicates a group's clean and corrupted rows into
one development set, because that would inflate the sample without adding
independent information.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from mpvs.metrics import accuracy

CLEAN_KIND = "clean"
DEVELOPMENT = "development"
TEST = "test"


@dataclass(frozen=True)
class Candidate:
    """One audited configuration and its measured weight storage."""

    candidate_id: str
    weight_bytes: int
    order_index: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "weight_bytes": self.weight_bytes,
            "order_index": self.order_index,
        }


@dataclass(frozen=True)
class Selection:
    cap_bytes: int
    strategy: str
    candidate_id: str
    development_accuracy: float
    development_n: int
    eligible: tuple[str, ...]
    tied_with: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "cap_bytes": self.cap_bytes,
            "strategy": self.strategy,
            "candidate_id": self.candidate_id,
            "development_accuracy": self.development_accuracy,
            "development_n": self.development_n,
            "eligible": list(self.eligible),
            "tied_with": list(self.tied_with),
        }


def eligible_candidates(candidates: Sequence[Candidate], cap_bytes: int) -> list[Candidate]:
    return sorted(
        (c for c in candidates if c.weight_bytes <= cap_bytes),
        key=lambda c: (c.weight_bytes, c.order_index),
    )


def feasible_caps(candidates: Sequence[Candidate], minimum: int = 2) -> list[int]:
    """Exact thresholds admitting at least `minimum` distinct candidates."""
    sizes = sorted({c.weight_bytes for c in candidates})
    return [size for size in sizes if len(eligible_candidates(candidates, size)) >= minimum]


def _group_bucket(group_id: str, seed: int, salt: str) -> float:
    """Stable per-group number in [0, 1) used for mixture assignment."""
    payload = f"{seed}\0{salt}\0{group_id}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def assign_mixture_groups(
    group_ids: Iterable[str], target_fraction: float, seed: int, salt: str = "mixture-v1"
) -> dict[str, str]:
    """Assign whole groups to 'target' or 'clean'.

    Uses a deterministic hash rank and takes the lowest-ranked groups so the
    realized count matches the requested fraction exactly after rounding,
    rather than drifting with a per-group coin flip.
    """
    if not 0.0 <= target_fraction <= 1.0:
        raise ValueError("target_fraction must be between 0 and 1")
    groups = sorted(set(group_ids))
    if not groups:
        return {}
    ranked = sorted(groups, key=lambda g: (_group_bucket(g, seed, salt), g))
    take = int(round(len(ranked) * target_fraction))
    target = set(ranked[:take])
    return {g: ("target" if g in target else "clean") for g in groups}


def development_rows_for_strategy(
    rows: Sequence[dict[str, Any]],
    strategy: str,
    *,
    seed: int,
    target_fraction: float | None = None,
    target_kind: str | None = None,
    target_severity_id: str | None = None,
) -> list[dict[str, Any]]:
    """Pick the development rows a strategy is allowed to score on.

    Every strategy sees one row per question group per condition class, so the
    sample size and the distinct-image count stay constant across strategies.
    """
    development = [r for r in rows if r.get("split") == DEVELOPMENT]
    clean = [r for r in development if r.get("corruption_kind") == CLEAN_KIND]
    target = [
        r
        for r in development
        if _matches_target(r, target_kind, target_severity_id)
    ]

    if strategy == "clean":
        return clean
    if strategy == "target":
        return target
    if strategy == "mixed":
        if target_fraction is None:
            raise ValueError("mixed selection requires a target_fraction")
        groups = {r["group_id"] for r in development}
        assignment = assign_mixture_groups(groups, target_fraction, seed)
        chosen: list[dict[str, Any]] = []
        for row in development:
            side = assignment.get(row["group_id"])
            is_clean = row.get("corruption_kind") == CLEAN_KIND
            is_target = _matches_target(row, target_kind, target_severity_id)
            if side == "clean" and is_clean:
                chosen.append(row)
            elif side == "target" and is_target:
                chosen.append(row)
        return chosen
    raise ValueError(f"unknown selection strategy: {strategy!r}")


def select_at_cap(
    rows_by_candidate: dict[str, Sequence[dict[str, Any]]],
    candidates: Sequence[Candidate],
    cap_bytes: int,
    strategy: str,
    *,
    seed: int,
    target_fraction: float | None = None,
    target_kind: str | None = None,
    target_severity_id: str | None = None,
) -> Selection | None:
    """Choose one candidate at a cap using development rows only.

    Ties break toward lower measured weight storage, then by the frozen
    candidate order. Returns None when fewer than two candidates are eligible,
    because a cap with one candidate cannot express a choice.
    """
    eligible = eligible_candidates(candidates, cap_bytes)
    if len(eligible) < 2:
        return None

    scored: list[tuple[float, Candidate, int]] = []
    for candidate in eligible:
        rows = rows_by_candidate.get(candidate.candidate_id, [])
        subset = development_rows_for_strategy(
            rows,
            strategy,
            seed=seed,
            target_fraction=target_fraction,
            target_kind=target_kind,
            target_severity_id=target_severity_id,
        )
        scored.append((accuracy(subset), candidate, len(subset)))

    sample_sizes = {entry[2] for entry in scored}
    if len(sample_sizes) != 1 or sample_sizes == {0}:
        raise ValueError(
            f"eligible candidates do not share one non-empty development budget: {sorted(sample_sizes)}"
        )

    best_accuracy = max(entry[0] for entry in scored)
    tied = [entry for entry in scored if entry[0] == best_accuracy]
    tied.sort(key=lambda entry: (entry[1].weight_bytes, entry[1].order_index))
    winner_accuracy, winner, n = tied[0]

    return Selection(
        cap_bytes=cap_bytes,
        strategy=strategy if target_fraction is None else f"{strategy}-{int(target_fraction * 100)}",
        candidate_id=winner.candidate_id,
        development_accuracy=winner_accuracy,
        development_n=n,
        eligible=tuple(c.candidate_id for c in eligible),
        tied_with=tuple(entry[1].candidate_id for entry in tied[1:]),
    )


def _matches_target(
    row: dict[str, Any], target_kind: str | None, target_severity_id: str | None
) -> bool:
    if row.get("corruption_kind") == CLEAN_KIND:
        return False
    if target_kind is not None and row.get("corruption_kind") != target_kind:
        return False
    return target_severity_id is None or row.get("corruption_severity_id") == target_severity_id


def target_test_rows(
    rows: Sequence[dict[str, Any]],
    target_kind: str | None = None,
    target_severity_id: str | None = None,
) -> list[dict[str, Any]]:
    """Held-out rows under the shifted condition. Used only after selection."""
    return [
        r
        for r in rows
        if r.get("split") == TEST and _matches_target(r, target_kind, target_severity_id)
    ]


def delta_percentage_points(
    rows_by_candidate: dict[str, Sequence[dict[str, Any]]],
    target_selected: str,
    source_selected: str,
    target_kind: str | None = None,
    target_severity_id: str | None = None,
) -> dict[str, Any]:
    """Δ = target-selected minus source-selected accuracy on the same test rows."""
    target_rows = target_test_rows(
        rows_by_candidate.get(target_selected, []), target_kind, target_severity_id
    )
    source_rows = target_test_rows(
        rows_by_candidate.get(source_selected, []), target_kind, target_severity_id
    )
    target_ids = {row["variant_id"] for row in target_rows}
    source_ids = {row["variant_id"] for row in source_rows}
    if not target_ids or target_ids != source_ids:
        raise ValueError("selected candidates do not share the same non-empty target test variants")
    target_accuracy = accuracy(target_rows)
    source_accuracy = accuracy(source_rows)
    return {
        "target_selected_candidate": target_selected,
        "source_selected_candidate": source_selected,
        "target_selected_accuracy": target_accuracy,
        "source_selected_accuracy": source_accuracy,
        "delta_percentage_points": 100.0 * (target_accuracy - source_accuracy),
        "test_n": len(target_rows),
        "identical_selection": target_selected == source_selected,
        "target_kind": target_kind,
        "target_severity_id": target_severity_id,
    }
