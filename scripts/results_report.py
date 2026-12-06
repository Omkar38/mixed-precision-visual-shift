#!/usr/bin/env python3
"""Build a readable status report from whatever the sweep has produced so far.

Written to be run repeatedly while a sweep is still in progress: it reports
coverage honestly, labels every partial number as preliminary, and refuses to
present a Delta that the data cannot yet support. The point is to see what is
happening without waiting for the run to finish.

Reads the Drive (or any) results tree:

    <root>/prediction-cache/<dataset>/full-v2/<candidate>.jsonl
    <root>/results/final-colab/<dataset>/m1-audit/t4-reproduction.json
    <root>/results/final-colab/<dataset>/pilot-summary.json
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
from typing import Any

CANDIDATE_ORDER = [
    "v-nf4_c-nf4_l-nf4",
    "v-nf4_c-fp16_l-nf4",
    "v-fp16_c-nf4_l-nf4",
    "v-fp16_c-fp16_l-nf4",
    "v-nf4_c-nf4_l-fp16",
    "v-nf4_c-fp16_l-fp16",
    "v-fp16_c-nf4_l-fp16",
    "v-fp16_c-fp16_l-fp16",
]


def read_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # torn trailing line from an interrupted session
    return rows


def pct(numerator: int, denominator: int) -> str:
    return f"{numerator / denominator:.1%}" if denominator else "n/a"


def fmt(value: float | None, places: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{places}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--dataset", default="celeba-core-v1")
    parser.add_argument("--variants", type=pathlib.Path, default=None,
                        help="variant manifest, to compute expected totals")
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    root = args.root
    cache_dir = root / "prediction-cache" / args.dataset / "full-v2"
    results_dir = root / "results" / "final-colab" / args.dataset

    out: list[str] = []
    w = out.append

    w(f"# Sweep status — {args.dataset}\n")
    w("Generated from the live prediction cache. Numbers from an incomplete sweep "
      "are preliminary and are labelled as such; they are not experimental results.\n")

    # ---------------- M1 reproduction ----------------
    w("## 1. M1 component-control audit\n")
    repro_path = results_dir / "m1-audit" / "t4-reproduction.json"
    if repro_path.is_file():
        repro = json.loads(repro_path.read_text())
        ok = repro.get("reproduced")
        w(f"**Reproduced the accepted T4 reference: {'yes' if ok else 'NO'}** "
          f"({repro.get('candidates_observed')}/{repro.get('candidates_expected')} candidates)\n")
        w("| Candidate | Audited (T4) bytes | Observed bytes | Delta |")
        w("|---|---:|---:|---:|")
        for row in repro.get("rows", []):
            w(f"| `{row['candidate']}` | {row.get('expected_bytes', 0):,} | "
              f"{row.get('observed_bytes', 0):,} | {row.get('delta_bytes', 0):+,} |")
        w("")
        if repro.get("failures"):
            w("Failures:\n")
            for item in repro["failures"]:
                w(f"- {item}")
            w("")
        else:
            w("NF4 weight storage is a deterministic function of the checkpoint and the "
              "quantizer policy, so reproducing these byte counts on different hardware "
              "confirms the measured memory caps still hold.\n")
    else:
        w("_No reproduction report found._\n")

    # ---------------- pilot ----------------
    w("## 2. Throughput pilot\n")
    pilot_path = results_dir / "pilot-summary.json"
    if pilot_path.is_file():
        pilot = json.loads(pilot_path.read_text())
        t = pilot.get("throughput", pilot)
        w("| Measure | Value |")
        w("|---|---:|")
        for key, label in (
            ("generated", "answers generated"),
            ("valid_answers", "valid"),
            ("invalid_answers", "invalid (counted incorrect)"),
            ("correct_answers", "correct"),
            ("infrastructure_failures", "infrastructure failures"),
            ("seconds_per_generated_answer", "seconds per answer"),
            ("answers_per_hour", "answers per hour"),
        ):
            if key in t:
                value = t[key]
                cell = f"{value:,.2f}" if isinstance(value, float) else f"{value:,}"
                w(f"| {label} | {cell} |")
        w("")
    else:
        w("_No pilot summary found._\n")

    # ---------------- sweep coverage ----------------
    w("## 3. Sweep coverage\n")
    shards = sorted(cache_dir.glob("*.jsonl")) if cache_dir.is_dir() else []
    if not shards:
        w(f"_No cache shards under {cache_dir}._\n")
        args.output.write_text("\n".join(out) + "\n")
        print(f"wrote {args.output} (no data yet)")
        return 0

    by_candidate = {s.stem: read_rows(s) for s in shards}
    expected = None
    if args.variants and args.variants.is_file():
        expected = sum(1 for line in args.variants.open() if line.strip())

    total = sum(len(r) for r in by_candidate.values())
    want = expected * len(CANDIDATE_ORDER) if expected else None
    w(f"**{total:,} answers cached**" + (f" of {want:,} ({pct(total, want)})" if want else "") + "\n")

    w("| Candidate | Answers | Complete |")
    w("|---|---:|---:|")
    for cid in CANDIDATE_ORDER:
        n = len(by_candidate.get(cid, []))
        w(f"| `{cid}` | {n:,} | " + (pct(n, expected) if expected else "—") + " |")
    w("")

    # ---------------- preliminary accuracy ----------------
    complete = expected is not None and all(
        len(by_candidate.get(c, [])) >= expected for c in CANDIDATE_ORDER
    )
    w("## 4. Accuracy by configuration" + ("" if complete else " (preliminary)") + "\n")
    if not complete:
        w("> The sweep is incomplete, so these pool whatever rows exist and mix the "
          "development and test splits. They indicate direction only. A reportable "
          "result requires every candidate to cover an identical variant set, and "
          "selection must read development rows alone.\n")

    conditions: list[str] = []
    for rows in by_candidate.values():
        for r in rows:
            key = f"{r.get('corruption_kind')}:{r.get('corruption_severity_id')}"
            if key not in conditions:
                conditions.append(key)
    conditions.sort(key=lambda c: (c.split(":")[0] != "clean", c))

    header = "| Candidate | n | Accuracy | Invalid | " + " | ".join(
        c.split(":")[1] for c in conditions) + " |"
    w(header)
    w("|---|---:|---:|---:|" + "---:|" * len(conditions))
    for cid in CANDIDATE_ORDER:
        rows = by_candidate.get(cid, [])
        if not rows:
            continue
        acc = sum(bool(r.get("correct")) for r in rows) / len(rows)
        invalid = sum(not r.get("valid") for r in rows)
        cells = []
        for cond in conditions:
            kind, sev = cond.split(":")
            subset = [r for r in rows
                      if r.get("corruption_kind") == kind
                      and r.get("corruption_severity_id") == sev]
            cells.append(fmt(sum(bool(r.get("correct")) for r in subset) / len(subset), 3)
                         if subset else "—")
        w(f"| `{cid}` | {len(rows):,} | **{acc:.3f}** | {invalid} | " + " | ".join(cells) + " |")
    w("")

    # ---------------- observations ----------------
    w("## 5. What the numbers show\n")
    scored = {c: sum(bool(r.get("correct")) for r in rows) / len(rows)
              for c, rows in by_candidate.items() if rows}
    if scored:
        best, worst = max(scored.values()), min(scored.values())
        w(f"- Spread across configurations: **{100 * (best - worst):.1f} percentage points** "
          f"({worst:.3f} to {best:.3f}).")
        fp16_backbone = [a for c, a in scored.items() if c.endswith("l-fp16")]
        nf4_backbone = [a for c, a in scored.items() if c.endswith("l-nf4")]
        if fp16_backbone and nf4_backbone:
            gap = 100 * (sum(fp16_backbone) / len(fp16_backbone)
                         - sum(nf4_backbone) / len(nf4_backbone))
            w(f"- FP16 language backbone averages **{gap:+.1f} pp** against NF4 backbone.")
        # connector pairs differ only in connector precision
        pairs = [("v-fp16_c-fp16_l-fp16", "v-fp16_c-nf4_l-fp16"),
                 ("v-nf4_c-fp16_l-fp16", "v-nf4_c-nf4_l-fp16"),
                 ("v-fp16_c-fp16_l-nf4", "v-fp16_c-nf4_l-nf4"),
                 ("v-nf4_c-fp16_l-nf4", "v-nf4_c-nf4_l-nf4")]
        deltas = [100 * (scored[a] - scored[b]) for a, b in pairs if a in scored and b in scored]
        if deltas:
            w(f"- Connector precision moves accuracy by at most "
              f"**{max(abs(d) for d in deltas):.1f} pp** across the pairs that differ only in it, "
              f"for a measured 30.5 MB.")

    all_rows = [r for rows in by_candidate.values() for r in rows]
    if all_rows:
        clean = [r for r in all_rows if r.get("corruption_kind") == "clean"]
        corrupted = [r for r in all_rows if r.get("corruption_kind") != "clean"]
        if clean and corrupted:
            drop = 100 * (sum(bool(r.get("correct")) for r in clean) / len(clean)
                          - sum(bool(r.get("correct")) for r in corrupted) / len(corrupted))
            w(f"- Corruption costs **{drop:.1f} pp** on average against clean images.")
            if drop < 5:
                w("  - A degradation this small leaves little room for configuration choice "
                  "to interact with the shift, so Delta is likely to come out near zero. "
                  "That is a valid outcome, but the severity window should be reported as "
                  "a limitation.")
        invalid_total = sum(not r.get("valid") for r in all_rows)
        w(f"- Invalid answers: **{invalid_total}** of {len(all_rows):,} "
          f"({pct(invalid_total, len(all_rows))}). Invalid answers count as incorrect.")
    w("")

    w("## 6. Not yet established\n")
    w("- No Delta. Selection requires complete, identical coverage across candidates.")
    w("- Development and test are pooled above; the real analysis must keep them apart.")
    w("- Memory caps are measured but the experimental caps are not frozen.")
    w("")

    args.output.write_text("\n".join(out) + "\n")
    print(f"wrote {args.output}")
    print(f"  {total:,} answers across {len(by_candidate)} candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
