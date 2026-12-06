"""Paired cluster bootstrap and selection stability.

Clustering is mandatory. The five conditions of one image are not five
independent observations: they share a subject, a scene, and a correct answer.
Treating them as independent shrinks the interval by roughly the square root of
the cluster size and manufactures significance that is not there. So resampling
draws whole groups (the CelebA identity, the POPE original image) and carries
every question and variant of that group along with it.

Pairing matters for the same reason it does in a paired t-test. Both Δ terms
are measured on the same test items, so the resample must score both candidates
on the identical redrawn groups. Bootstrapping the difference directly cancels
item difficulty; bootstrapping two accuracies independently does not.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from mpvs.metrics import accuracy
from mpvs.selection import (
    Candidate,
    delta_percentage_points,
    select_at_cap,
    target_test_rows,
)


@dataclass(frozen=True)
class Interval:
    point: float
    low: float
    high: float
    level: float
    resamples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_estimate": self.point,
            "ci_low": self.low,
            "ci_high": self.high,
            "confidence_level": self.level,
            "resamples": self.resamples,
            "width": self.high - self.low,
            "excludes_zero": (self.low > 0.0) or (self.high < 0.0),
        }


def _rows_by_group(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(row["group_id"], []).append(row)
    return buckets


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        raise ValueError("cannot take a percentile of an empty sample")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = q * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def paired_delta_interval(
    rows_by_candidate: dict[str, Sequence[dict[str, Any]]],
    target_selected: str,
    source_selected: str,
    *,
    resamples: int = 2000,
    level: float = 0.95,
    seed: int = 590,
    target_kind: str | None = None,
    target_severity_id: str | None = None,
) -> Interval:
    """Percentile bootstrap on Δ, resampling whole groups, paired by group."""
    target_groups = _rows_by_group(
        target_test_rows(
            rows_by_candidate.get(target_selected, []), target_kind, target_severity_id
        )
    )
    source_groups = _rows_by_group(
        target_test_rows(
            rows_by_candidate.get(source_selected, []), target_kind, target_severity_id
        )
    )

    shared = sorted(set(target_groups) & set(source_groups))
    if not shared:
        raise ValueError("the two selected candidates share no test groups; cannot pair")

    point = 100.0 * (
        accuracy([r for g in shared for r in target_groups[g]])
        - accuracy([r for g in shared for r in source_groups[g]])
    )

    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        drawn = [shared[rng.randrange(len(shared))] for _ in range(len(shared))]
        target_rows = [r for g in drawn for r in target_groups[g]]
        source_rows = [r for g in drawn for r in source_groups[g]]
        deltas.append(100.0 * (accuracy(target_rows) - accuracy(source_rows)))

    tail = (1.0 - level) / 2.0
    return Interval(
        point=point,
        low=_percentile(deltas, tail),
        high=_percentile(deltas, 1.0 - tail),
        level=level,
        resamples=resamples,
    )


def accuracy_interval(
    rows: Sequence[dict[str, Any]],
    *,
    resamples: int = 2000,
    level: float = 0.95,
    seed: int = 590,
) -> Interval:
    """Cluster bootstrap on a single accuracy, resampling whole groups."""
    groups = _rows_by_group(rows)
    keys = sorted(groups)
    if not keys:
        raise ValueError("cannot bootstrap an empty row set")
    point = 100.0 * accuracy(rows)
    rng = random.Random(seed)
    values: list[float] = []
    for _ in range(resamples):
        drawn = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        values.append(100.0 * accuracy([r for g in drawn for r in groups[g]]))
    tail = (1.0 - level) / 2.0
    return Interval(point, _percentile(values, tail), _percentile(values, 1.0 - tail), level, resamples)


def selection_stability(
    rows_by_candidate: dict[str, Sequence[dict[str, Any]]],
    candidates: Sequence[Candidate],
    cap_bytes: int,
    strategy: str,
    *,
    target_fraction: float | None = None,
    resamples: int = 500,
    seed: int = 590,
    target_kind: str | None = None,
    target_severity_id: str | None = None,
) -> dict[str, Any]:
    """How often each candidate wins when the development set is resampled.

    This is reported next to Δ. If the winner flips constantly, Δ is measuring
    noise in the selection procedure rather than a property of the model, and
    that has to be said rather than buried.
    """
    development_groups = sorted(
        {
            row["group_id"]
            for rows in rows_by_candidate.values()
            for row in rows
            if row.get("split") == "development"
        }
    )
    if not development_groups:
        raise ValueError("no development rows available for stability analysis")

    rng = random.Random(seed)
    wins: Counter[str] = Counter()
    undecided = 0

    for _ in range(resamples):
        drawn = [
            development_groups[rng.randrange(len(development_groups))]
            for _ in development_groups
        ]
        multiplicity = Counter(drawn)
        resampled = {
            candidate_id: [row for row in rows if row.get("split") != "development"]
            + [
                row
                for row in rows
                if row.get("split") == "development"
                for _ in range(multiplicity.get(row["group_id"], 0))
            ]
            for candidate_id, rows in rows_by_candidate.items()
        }
        selection = select_at_cap(
            resampled,
            candidates,
            cap_bytes,
            strategy,
            seed=seed,
            target_fraction=target_fraction,
            target_kind=target_kind,
            target_severity_id=target_severity_id,
        )
        if selection is None:
            undecided += 1
        else:
            wins[selection.candidate_id] += 1

    decided = sum(wins.values())
    return {
        "cap_bytes": cap_bytes,
        "strategy": strategy if target_fraction is None else f"{strategy}-{int(target_fraction * 100)}",
        "resamples": resamples,
        "undecided": undecided,
        "win_counts": dict(wins.most_common()),
        "win_frequencies": {k: v / decided for k, v in wins.most_common()} if decided else {},
        "modal_candidate": wins.most_common(1)[0][0] if wins else None,
        "modal_frequency": (wins.most_common(1)[0][1] / decided) if decided else None,
    }
