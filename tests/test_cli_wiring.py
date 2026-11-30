"""Guards against wiring bugs that would only surface on the cluster.

A bad import inside a lazily-imported CLI branch costs a queue slot and hours
of waiting to discover. These tests exercise those branches on CPU.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "mpvs.cli", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/bin:/bin:/usr/local/bin"},
    )


def test_m3_run_imports_resolve_and_reject_unknown_candidate(tmp_path):
    """Exercises m3-run's import block without needing a GPU or a model."""
    result = run_cli(
        "m3-run",
        "--candidate", "definitely-not-a-candidate",
        "--variants", str(tmp_path / "v.jsonl"),
        "--image-root", str(tmp_path),
        "--cache", str(tmp_path / "c.jsonl"),
    )
    assert result.returncode == 2, result.stderr
    assert "unknown candidate" in result.stdout
    assert "ImportError" not in result.stderr


def test_every_subcommand_has_help():
    for command in ("candidates", "audit", "summarize", "m3-run", "m4-analyze"):
        result = run_cli(command, "--help")
        assert result.returncode == 0, f"{command}: {result.stderr}"


def test_sweep_array_matches_the_frozen_candidate_grid():
    """An off-by-one here would audit one candidate twice and skip another."""
    grid = [c["id"] for c in json.loads(run_cli("candidates").stdout)]
    slurm = (REPO / "seawulf" / "m3_sweep_a100.slurm").read_text()
    listed = re.search(r"CANDIDATES=\((.*?)\n\)", slurm, re.S).group(1).split()
    assert listed == sorted(grid), "sweep array order must match `mpvs candidates`"
    assert f"--array=0-{len(grid) - 1}" in slurm


def test_audit_slurm_covers_every_candidate():
    slurm = (REPO / "seawulf" / "m1_audit_a100.slurm").read_text()
    grid = [c["id"] for c in json.loads(run_cli("candidates").stdout)]
    listed = re.search(r"CANDIDATES=\((.*?)\n\)", slurm, re.S).group(1).split()
    assert sorted(listed) == sorted(grid)


def test_t4_reference_matches_the_candidate_grid():
    reference = json.loads((REPO / "seawulf" / "t4_reference.json").read_text())
    grid = {c["id"] for c in json.loads(run_cli("candidates").stdout)}
    assert set(reference["total_weight_bytes"]) == grid


def test_t4_reference_savings_are_additive():
    """The additivity cross-check is the audit's strongest evidence; keep it true."""
    reference = json.loads((REPO / "seawulf" / "t4_reference.json").read_text())
    totals = reference["total_weight_bytes"]
    savings = reference["component_savings_bytes"]
    all_fp16 = totals["v-fp16_c-fp16_l-fp16"]
    all_nf4 = totals["v-nf4_c-nf4_l-nf4"]
    assert all_fp16 - sum(savings.values()) == all_nf4

    # Each single-component saving must also match its own candidate.
    assert all_fp16 - savings["vision"] == totals["v-nf4_c-fp16_l-fp16"]
    assert all_fp16 - savings["connector"] == totals["v-fp16_c-nf4_l-fp16"]
    assert all_fp16 - savings["language"] == totals["v-fp16_c-fp16_l-nf4"]


def test_default_analysis_caps_admit_four_and_six_candidates():
    """The documented caps must really be the 4- and 6-candidate thresholds."""
    from mpvs.selection import Candidate, eligible_candidates

    reference = json.loads((REPO / "seawulf" / "t4_reference.json").read_text())
    ordered = sorted(reference["total_weight_bytes"].items(), key=lambda kv: kv[1])
    candidates = [Candidate(cid, b, i) for i, (cid, b) in enumerate(ordered)]

    script = (REPO / "seawulf" / "m4_analyze.sh").read_text()
    caps = [int(v) for v in re.search(r"MPVS_CAPS:-([\d,]+)", script).group(1).split(",")]
    assert [len(eligible_candidates(candidates, cap)) for cap in caps] == [4, 6]
