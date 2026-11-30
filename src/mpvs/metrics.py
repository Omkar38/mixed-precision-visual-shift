"""Scoring over cached predictions.

Invalid answers are counted as incorrect, never dropped. An invalid answer is
also never counted as a positive prediction, so it cannot inflate precision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

POSITIVE = "yes"


@dataclass(frozen=True)
class Scores:
    n: int
    correct: int
    invalid: int
    accuracy: float
    precision: float | None
    recall: float | None
    f1: float | None
    invalid_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "correct": self.correct,
            "invalid": self.invalid,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "invalid_rate": self.invalid_rate,
        }


def score(rows: Iterable[dict[str, Any]]) -> Scores:
    rows = list(rows)
    n = len(rows)
    if n == 0:
        return Scores(0, 0, 0, 0.0, None, None, None, 0.0)

    correct = sum(1 for row in rows if row.get("correct"))
    invalid = sum(1 for row in rows if not row.get("valid"))

    # An invalid answer is not a prediction of "yes", so it never enters tp/fp.
    tp = sum(1 for r in rows if r.get("valid") and r.get("parsed") == POSITIVE and r["label"] == POSITIVE)
    fp = sum(1 for r in rows if r.get("valid") and r.get("parsed") == POSITIVE and r["label"] != POSITIVE)
    fn = sum(
        1
        for r in rows
        if r["label"] == POSITIVE and not (r.get("valid") and r.get("parsed") == POSITIVE)
    )

    precision = tp / (tp + fp) if (tp + fp) else None
    recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return Scores(
        n=n,
        correct=correct,
        invalid=invalid,
        accuracy=correct / n,
        precision=precision,
        recall=recall,
        f1=f1,
        invalid_rate=invalid / n,
    )


def accuracy(rows: Sequence[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if row.get("correct")) / len(rows)


def group_by(rows: Iterable[dict[str, Any]], key: str) -> dict[Any, list[dict[str, Any]]]:
    buckets: dict[Any, list[dict[str, Any]]] = {}
    for row in rows:
        buckets.setdefault(row.get(key), []).append(row)
    return buckets
