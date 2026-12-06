"""Hand-computed fixtures for selection, Δ, and the bootstrap.

Rows are synthetic and deliberately rigged so the right answer is known by
construction, not by running the code and trusting whatever came out.
"""

import pytest

from mpvs.bootstrap import paired_delta_interval, selection_stability
from mpvs.metrics import score
from mpvs.selection import (
    Candidate,
    assign_mixture_groups,
    delta_percentage_points,
    development_rows_for_strategy,
    eligible_candidates,
    feasible_caps,
    select_at_cap,
)

CANDIDATES = [
    Candidate("small", 1_000, 0),
    Candidate("medium", 2_000, 1),
    Candidate("large", 3_000, 2),
]


def row(
    candidate,
    group,
    split,
    kind,
    correct,
    label="yes",
    valid=True,
    parsed=None,
    severity=None,
):
    return {
        "key_fields": {"candidate_id": candidate},
        "variant_id": f"{group}::{kind}",
        "group_id": group,
        "split": split,
        "corruption_kind": kind,
        "corruption_severity_id": severity or ("clean" if kind == "clean" else "s1"),
        "label": label,
        "parsed": parsed if parsed is not None else (label if correct else "no"),
        "valid": valid,
        "correct": correct,
    }


def test_eligibility_is_inclusive_of_the_cap():
    assert [c.candidate_id for c in eligible_candidates(CANDIDATES, 2_000)] == ["small", "medium"]
    assert [c.candidate_id for c in eligible_candidates(CANDIDATES, 1_999)] == ["small"]


def test_feasible_caps_need_two_candidates():
    assert feasible_caps(CANDIDATES) == [2_000, 3_000]


def test_single_candidate_cap_returns_no_selection():
    """A cap with one eligible candidate cannot express a choice."""
    rows = {"small": [row("small", "g1", "development", "clean", True)]}
    assert select_at_cap(rows, CANDIDATES, 1_000, "clean", seed=1) is None


def test_selection_uses_development_only():
    """Test rows must not influence the winner, even when they disagree."""
    rows = {
        "small": [
            row("small", "g1", "development", "clean", True),
            row("small", "g1", "test", "darkness", False),
        ],
        "medium": [
            row("medium", "g1", "development", "clean", False),
            row("medium", "g1", "test", "darkness", True),
        ],
    }
    chosen = select_at_cap(rows, CANDIDATES, 2_000, "clean", seed=1)
    assert chosen.candidate_id == "small"


def test_ties_break_toward_lower_memory_then_order():
    rows = {
        "small": [row("small", "g1", "development", "clean", True)],
        "medium": [row("medium", "g1", "development", "clean", True)],
    }
    chosen = select_at_cap(rows, CANDIDATES, 2_000, "clean", seed=1)
    assert chosen.candidate_id == "small"
    assert chosen.tied_with == ("medium",)


def test_clean_and_target_can_disagree():
    """The whole study exists because this is possible."""
    rows = {
        "small": [
            row("small", "g1", "development", "clean", True),
            row("small", "g1", "development", "blur", False),
        ],
        "medium": [
            row("medium", "g1", "development", "clean", False),
            row("medium", "g1", "development", "blur", True),
        ],
    }
    assert select_at_cap(rows, CANDIDATES, 2_000, "clean", seed=1).candidate_id == "small"
    assert select_at_cap(rows, CANDIDATES, 2_000, "target", seed=1).candidate_id == "medium"


def test_mixture_assigns_whole_groups_and_hits_the_fraction():
    groups = [f"g{i}" for i in range(100)]
    assignment = assign_mixture_groups(groups, 0.25, seed=590)
    assert sum(1 for v in assignment.values() if v == "target") == 25
    assert assign_mixture_groups(groups, 0.25, seed=590) == assignment  # deterministic


def test_mixture_never_duplicates_a_group_across_conditions():
    """A group contributes clean rows or target rows, never both."""
    rows = [
        row("small", "g1", "development", "clean", True),
        row("small", "g1", "development", "blur", True),
        row("small", "g2", "development", "clean", True),
        row("small", "g2", "development", "blur", True),
    ]
    chosen = development_rows_for_strategy(rows, "mixed", seed=590, target_fraction=0.5)
    by_group = {}
    for item in chosen:
        by_group.setdefault(item["group_id"], set()).add(item["corruption_kind"])
    for kinds in by_group.values():
        assert len(kinds) == 1


def test_target_condition_is_filtered_and_mixture_budget_matches_clean():
    rows = []
    for group in ("g1", "g2"):
        rows.extend(
            [
                row("small", group, "development", "clean", True),
                row("small", group, "development", "darkness", True, severity="d1"),
                row("small", group, "development", "darkness", False, severity="d2"),
                row("small", group, "development", "blur", False, severity="b1"),
            ]
        )
    clean = development_rows_for_strategy(rows, "clean", seed=1)
    target = development_rows_for_strategy(
        rows, "target", seed=1, target_kind="darkness", target_severity_id="d1"
    )
    mixed = development_rows_for_strategy(
        rows,
        "mixed",
        seed=1,
        target_fraction=0.5,
        target_kind="darkness",
        target_severity_id="d1",
    )
    assert len(clean) == len(target) == len(mixed) == 2
    assert {r["corruption_severity_id"] for r in target} == {"d1"}


def test_delta_is_computed_on_target_test_rows_only():
    rows = {
        "small": [
            row("small", "g1", "test", "clean", True),
            row("small", "g1", "test", "blur", False),
        ],
        "medium": [
            row("medium", "g1", "test", "clean", False),
            row("medium", "g1", "test", "blur", True),
        ],
    }
    result = delta_percentage_points(rows, "medium", "small")
    assert result["test_n"] == 1
    assert result["delta_percentage_points"] == pytest.approx(100.0)


def test_identical_selection_gives_zero_delta():
    rows = {"small": [row("small", "g1", "test", "blur", True)]}
    result = delta_percentage_points(rows, "small", "small")
    assert result["delta_percentage_points"] == 0.0
    assert result["identical_selection"] is True


def test_negative_delta_is_representable():
    """A negative Δ is a valid outcome and must not be clamped."""
    rows = {
        "small": [row("small", "g1", "test", "blur", True)],
        "medium": [row("medium", "g1", "test", "blur", False)],
    }
    assert delta_percentage_points(rows, "medium", "small")["delta_percentage_points"] == -100.0


def test_invalid_answers_count_as_incorrect_but_not_as_positives():
    rows = [
        row("c", "g1", "test", "blur", False, label="yes", valid=False, parsed=None),
        row("c", "g2", "test", "blur", True, label="yes", parsed="yes"),
    ]
    result = score(rows)
    assert result.invalid == 1
    assert result.accuracy == pytest.approx(0.5)
    assert result.precision == pytest.approx(1.0)  # the invalid row is not a false positive
    assert result.recall == pytest.approx(0.5)


def test_paired_bootstrap_clusters_by_group():
    """Perfectly separated candidates give an interval that excludes zero."""
    rows = {
        "small": [row("small", f"g{i}", "test", "blur", False) for i in range(30)],
        "medium": [row("medium", f"g{i}", "test", "blur", True) for i in range(30)],
    }
    interval = paired_delta_interval(rows, "medium", "small", resamples=200, seed=1)
    assert interval.point == pytest.approx(100.0)
    assert interval.low == pytest.approx(100.0)
    assert interval.to_dict()["excludes_zero"] is True


def test_bootstrap_requires_shared_groups():
    rows = {
        "small": [row("small", "g1", "test", "blur", True)],
        "medium": [row("medium", "g2", "test", "blur", True)],
    }
    with pytest.raises(ValueError):
        paired_delta_interval(rows, "medium", "small", resamples=10)


def test_selection_stability_reports_a_flip_rate():
    """A near-tie should not report a confidently stable winner."""
    rows = {
        "small": [
            row("small", f"g{i}", "development", "clean", i % 2 == 0) for i in range(20)
        ],
        "medium": [
            row("medium", f"g{i}", "development", "clean", i % 2 == 1) for i in range(20)
        ],
    }
    report = selection_stability(rows, CANDIDATES, 2_000, "clean", resamples=60, seed=7)
    assert report["modal_frequency"] < 1.0
    assert sum(report["win_counts"].values()) + report["undecided"] == 60


def test_selection_stability_preserves_repeated_cluster_draws(monkeypatch):
    """Sampling with replacement must not collapse duplicate groups into a set."""
    import mpvs.bootstrap as bootstrap
    from mpvs.selection import Selection

    rows = {
        candidate: [
            row(candidate, "g1", "development", "clean", True),
            row(candidate, "g2", "development", "clean", False),
        ]
        for candidate in ("small", "medium")
    }
    observed_sizes = []

    def fake_select(rows_by_candidate, candidates, cap_bytes, strategy, **kwargs):
        observed_sizes.append(
            len([r for r in rows_by_candidate["small"] if r["split"] == "development"])
        )
        return Selection(cap_bytes, strategy, "small", 0.5, 2, ("small", "medium"), ())

    monkeypatch.setattr(bootstrap, "select_at_cap", fake_select)
    bootstrap.selection_stability(rows, CANDIDATES, 2_000, "clean", resamples=20, seed=4)
    assert observed_sizes == [2] * 20
