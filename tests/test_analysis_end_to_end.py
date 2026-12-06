"""End-to-end M3 -> M4 on synthetic data with a known planted answer.

The fixture is rigged so clean selection and target selection must disagree,
and the resulting Δ is known by construction. If this test passes, the wiring
from cache to selection to bootstrap is sound; it says nothing about the real
model, which is the point of labelling synthetic success as not-evidence.
"""

import json
import hashlib

from PIL import Image

from mpvs.analysis import analyze, candidates_from_summary, rows_by_candidate
from mpvs.cache import PredictionCache
from mpvs.corruptions import CorruptionSpec, VariantRecord
from mpvs.data.records import AssignedRecord, NormalizedRecord
from mpvs.inference import run_candidate
from mpvs.prompting import EvaluationSpec

MODEL_SPEC = {
    "model_id": "m",
    "model_revision": "r",
    "processor_revision": "r",
}

# "vision_safe" is better on degraded images; "backbone_safe" is better on clean.
CANDIDATE_BYTES = {"vision_safe": 2_000, "backbone_safe": 1_000, "tiny": 500}

SPECS = [
    CorruptionSpec(kind="clean", severity_id="s0"),
    CorruptionSpec(kind="darkness", severity_id="d1", value=0.6),
]


def build_variants(image_root, groups):
    variants = []
    for index in range(groups):
        name = f"img{index}.png"
        Image.new("RGB", (8, 8), color=(index, 0, 0)).save(image_root / name)
        source_sha256 = hashlib.sha256((image_root / name).read_bytes()).hexdigest()
        split = "development" if index % 2 == 0 else "test"
        record = NormalizedRecord(
            dataset="celeba",
            original_image_id=f"img{index}",
            image_relpath=name,
            question_id=f"q{index}",
            question="Is this person wearing glasses?",
            label="yes",
            identity_id=f"id{index}",
            attribute="Eyeglasses",
            source_image_sha256=source_sha256,
        )
        assigned = AssignedRecord(record=record, split=split)
        variants.extend(VariantRecord(assigned=assigned, corruption=s) for s in SPECS)
    return variants


def answer_for(candidate, variant):
    """Planted behaviour: each candidate is strong in exactly one condition."""
    clean = variant.corruption.kind == "clean"
    if candidate == "backbone_safe":
        return "yes" if clean else "no"
    if candidate == "vision_safe":
        return "no" if clean else "yes"
    return "no"  # 'tiny' is simply bad everywhere


def test_full_pipeline_recovers_the_planted_delta(tmp_path):
    variants = build_variants(tmp_path, groups=40)
    cache_path = tmp_path / "cache.jsonl"

    for candidate in CANDIDATE_BYTES:
        run_candidate(
            variants=variants,
            image_root=tmp_path,
            cache=PredictionCache(cache_path),
            candidate_id=candidate,
            effective_signature=f"sig-{candidate}",
            model_spec=MODEL_SPEC,
            evaluation=EvaluationSpec(),
            generate=lambda image, question, c=candidate: "",
            log=lambda _m: None,
        )

    # Re-run with the planted answers keyed per variant. The first pass above
    # only proves the sweep is callable; now write the real fixture directly so
    # each candidate's behaviour depends on the condition.
    cache_path.unlink()
    cache = PredictionCache(cache_path)
    from mpvs.cache import CacheKeyFields

    evaluation = EvaluationSpec()
    for candidate in CANDIDATE_BYTES:
        for variant in variants:
            record = variant.assigned.record
            parsed = answer_for(candidate, variant)
            cache.append(
                CacheKeyFields(
                    model_id="m",
                    model_revision="r",
                    processor_revision="r",
                    candidate_id=candidate,
                    effective_configuration_signature=f"sig-{candidate}",
                    corruption_signature=variant.corruption.signature,
                    evaluation_signature=evaluation.signature,
                    source_image_sha256=record.source_image_sha256,
                    manifest_sha256="fixture-manifest",
                    runtime_signature="fixture-runtime",
                    variant_id=variant.variant_id,
                ),
                {
                    "variant_id": variant.variant_id,
                    "question_id": record.question_id,
                    "dataset": record.dataset,
                    "group_id": record.group_id,
                    "original_image_id": record.original_image_id,
                    "identity_id": record.identity_id,
                    "split": variant.assigned.split,
                    "corruption_kind": variant.corruption.kind,
                    "corruption_severity_id": variant.corruption.severity_id,
                    "corruption_value": variant.corruption.value,
                    "label": record.label,
                    "raw_generation": parsed,
                    "parsed": parsed,
                    "valid": True,
                    "correct": parsed == record.label,
                },
            )

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps({"candidate_weight_bytes": CANDIDATE_BYTES}))

    report = analyze(
        cache_path,
        summary_path,
        resamples=200,
        stability_resamples=50,
        target_kind="darkness",
        target_severity_id="d1",
    )

    assert report["coverage"]["complete"] is True
    caps = {entry["cap_bytes"]: entry for entry in report["caps"]}
    assert 2_000 in caps, "the cap admitting all three candidates must be analysed"

    top = caps[2_000]
    primary = top["primary"]
    # Clean selection prefers backbone_safe; target selection prefers vision_safe.
    assert primary["source_selected_candidate"] == "backbone_safe"
    assert primary["target_selected_candidate"] == "vision_safe"
    # On degraded test rows vision_safe is perfect and backbone_safe is always
    # wrong, so Δ is exactly +100 points.
    assert primary["delta_percentage_points"] == 100.0
    assert top["primary_interval"]["ci_low"] == 100.0
    assert top["primary_interval"]["excludes_zero"] is True

    # Selection must be stable here, because the planted gap is maximal.
    assert top["stability"]["clean"]["modal_candidate"] == "backbone_safe"
    assert top["stability"]["clean"]["modal_frequency"] == 1.0


def test_incomplete_coverage_is_rejected_not_analysed(tmp_path):
    """A half-finished sweep must never produce an unpaired Δ."""
    variants = build_variants(tmp_path, groups=4)
    cache_path = tmp_path / "cache.jsonl"
    cache = PredictionCache(cache_path)
    from mpvs.cache import CacheKeyFields

    evaluation = EvaluationSpec()
    for candidate, subset in (("backbone_safe", variants), ("vision_safe", variants[:2])):
        for variant in subset:
            record = variant.assigned.record
            cache.append(
                CacheKeyFields(
                    model_id="m",
                    model_revision="r",
                    processor_revision="r",
                    candidate_id=candidate,
                    effective_configuration_signature=f"sig-{candidate}",
                    corruption_signature=variant.corruption.signature,
                    evaluation_signature=evaluation.signature,
                    source_image_sha256=record.source_image_sha256,
                    manifest_sha256="fixture-manifest",
                    runtime_signature="fixture-runtime",
                    variant_id=variant.variant_id,
                ),
                {
                    "variant_id": variant.variant_id,
                    "group_id": record.group_id,
                    "split": variant.assigned.split,
                    "corruption_kind": variant.corruption.kind,
                    "label": record.label,
                    "parsed": "yes",
                    "valid": True,
                    "correct": True,
                },
            )

    summary_path = tmp_path / "summary.json"
    summary_path.write_text(
        json.dumps({"candidate_weight_bytes": {"backbone_safe": 1_000, "vision_safe": 2_000}})
    )
    import pytest

    with pytest.raises(ValueError, match="identical variant set"):
        analyze(
            cache_path,
            summary_path,
            resamples=50,
            stability_resamples=20,
            target_kind="darkness",
            target_severity_id="d1",
        )


def test_analysis_reads_a_sharded_cache_directory(tmp_path):
    """The sweep writes one shard per candidate; analysis must stitch them."""
    from mpvs.analysis import load_cache_rows
    from mpvs.cache import CacheKeyFields, PredictionCache

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for candidate in ("alpha", "beta"):
        shard = PredictionCache(cache_dir / f"{candidate}.jsonl")
        for index in range(3):
            shard.append(
                CacheKeyFields(
                    model_id="m",
                    model_revision="r",
                    processor_revision="r",
                    candidate_id=candidate,
                    effective_configuration_signature=f"sig-{candidate}",
                    corruption_signature="corr",
                    evaluation_signature="eval",
                    source_image_sha256="a" * 64,
                    manifest_sha256="b" * 64,
                    runtime_signature="runtime",
                    variant_id=f"q{index}::clean::s0",
                ),
                {"group_id": f"g{index}", "split": "test", "correct": True},
            )

    rows = load_cache_rows(cache_dir)
    assert len(rows) == 6
    assert {r["key_fields"]["candidate_id"] for r in rows} == {"alpha", "beta"}


def test_empty_cache_directory_is_an_error_not_an_empty_report(tmp_path):
    from mpvs.analysis import load_cache_rows

    empty = tmp_path / "cache"
    empty.mkdir()
    try:
        load_cache_rows(empty)
    except ValueError as exc:
        assert "no cache shards" in str(exc)
    else:
        raise AssertionError("an empty cache directory must raise")
