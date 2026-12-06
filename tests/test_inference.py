"""Sweep logic tested without a GPU by injecting the generate callable."""

from PIL import Image
import hashlib

from mpvs.cache import PredictionCache
from mpvs.corruptions import CorruptionSpec, VariantRecord
from mpvs.data.records import AssignedRecord, NormalizedRecord
from mpvs.inference import run_candidate
from mpvs.prompting import EvaluationSpec

MODEL_SPEC = {
    "model_id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    "model_revision": "482adb53",
    "processor_revision": "482adb53",
}


def make_variants(image_root, count=3):
    specs = [
        CorruptionSpec(kind="clean", severity_id="s0"),
        CorruptionSpec(kind="darkness", severity_id="d1", value=0.6),
    ]
    variants = []
    for index in range(count):
        name = f"img{index}.png"
        Image.new("RGB", (16, 16), color=(10 * index, 40, 80)).save(image_root / name)
        source_sha256 = hashlib.sha256((image_root / name).read_bytes()).hexdigest()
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
        assigned = AssignedRecord(record=record, split="development")
        variants.extend(VariantRecord(assigned=assigned, corruption=s) for s in specs)
    return variants


def test_sweep_caches_answers_and_scores_them(tmp_path):
    variants = make_variants(tmp_path)
    cache = PredictionCache(tmp_path / "cache.jsonl")
    counters = run_candidate(
        variants=variants,
        image_root=tmp_path,
        cache=cache,
        candidate_id="v-nf4_c-fp16_l-nf4",
        effective_signature="sig",
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        generate=lambda image, question: "Yes.",
        log=lambda _msg: None,
    )
    assert counters.generated == 6
    assert counters.correct == 6
    assert counters.invalid == 0
    assert len(cache) == 6


def test_rerun_skips_cached_work(tmp_path):
    """A resumed job must not pay for answers it already has."""
    variants = make_variants(tmp_path, count=2)
    path = tmp_path / "cache.jsonl"
    common = dict(
        image_root=tmp_path,
        candidate_id="v-nf4_c-fp16_l-nf4",
        effective_signature="sig",
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        log=lambda _msg: None,
    )
    run_candidate(
        variants=variants, cache=PredictionCache(path), generate=lambda i, q: "yes", **common
    )

    calls = []

    def generate(image, question):
        calls.append(question)
        return "yes"

    counters = run_candidate(
        variants=variants, cache=PredictionCache(path), generate=generate, **common
    )
    assert calls == []
    assert counters.cached == 4
    assert counters.generated == 0


def test_limit_counts_new_answers_and_resume_advances(tmp_path):
    """Chunk limits apply after cache skips, so every rerun advances."""
    variants = make_variants(tmp_path, count=4)
    path = tmp_path / "cache.jsonl"
    common = dict(
        variants=variants,
        image_root=tmp_path,
        candidate_id="c",
        effective_signature="sig",
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        generate=lambda i, q: "yes",
        log=lambda _msg: None,
        max_generated=3,
    )
    first = run_candidate(cache=PredictionCache(path), **common)
    second = run_candidate(cache=PredictionCache(path), **common)
    third = run_candidate(cache=PredictionCache(path), **common)
    assert (first.generated, second.generated, third.generated) == (3, 3, 2)
    assert len(PredictionCache(path)) == 8


def test_invalid_answer_is_cached_and_counted_incorrect(tmp_path):
    variants = make_variants(tmp_path, count=1)
    cache = PredictionCache(tmp_path / "cache.jsonl")
    counters = run_candidate(
        variants=variants,
        image_root=tmp_path,
        cache=cache,
        candidate_id="c",
        effective_signature="sig",
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        generate=lambda image, question: "I am not sure about that",
        log=lambda _msg: None,
    )
    assert counters.invalid == 2
    assert counters.correct == 0
    rows = list(cache.read_all())
    assert all(row["valid"] is False and row["correct"] is False for row in rows)
    assert all(row["parsed"] is None for row in rows)


def test_infrastructure_failure_is_not_cached(tmp_path):
    """A crash is a failure to rerun, not a model answer of 'wrong'."""
    variants = make_variants(tmp_path, count=2)
    cache = PredictionCache(tmp_path / "cache.jsonl")
    seen = {"n": 0}

    def flaky(image, question):
        seen["n"] += 1
        if seen["n"] == 1:
            raise RuntimeError("CUDA out of memory")
        return "no"

    counters = run_candidate(
        variants=variants,
        image_root=tmp_path,
        cache=cache,
        candidate_id="c",
        effective_signature="sig",
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        generate=flaky,
        log=lambda _msg: None,
    )
    assert counters.failed == 1
    assert counters.generated == 3
    assert len(cache) == 3  # the failed variant was not written

    # A rerun retries exactly the failed variant.
    retried = run_candidate(
        variants=variants,
        image_root=tmp_path,
        cache=PredictionCache(tmp_path / "cache.jsonl"),
        candidate_id="c",
        effective_signature="sig",
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        generate=lambda i, q: "yes",
        log=lambda _msg: None,
    )
    assert retried.generated == 1
    assert retried.cached == 3


def test_missing_image_is_an_infrastructure_failure(tmp_path):
    variants = make_variants(tmp_path, count=1)
    (tmp_path / "img0.png").unlink()
    cache = PredictionCache(tmp_path / "cache.jsonl")
    counters = run_candidate(
        variants=variants,
        image_root=tmp_path,
        cache=cache,
        candidate_id="c",
        effective_signature="sig",
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        generate=lambda i, q: "yes",
        log=lambda _msg: None,
    )
    assert counters.failed == 2
    assert len(cache) == 0


def test_different_candidates_do_not_share_cache_entries(tmp_path):
    """The candidate id is part of the key, so answers never cross over."""
    variants = make_variants(tmp_path, count=1)
    path = tmp_path / "cache.jsonl"
    common = dict(
        variants=variants,
        image_root=tmp_path,
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        generate=lambda i, q: "yes",
        log=lambda _msg: None,
    )
    run_candidate(cache=PredictionCache(path), candidate_id="a", effective_signature="sa", **common)
    counters = run_candidate(
        cache=PredictionCache(path), candidate_id="b", effective_signature="sb", **common
    )
    assert counters.cached == 0
    assert counters.generated == 2
    assert len(PredictionCache(path)) == 4


def test_variants_load_question_major_so_partial_runs_stay_paired(tmp_path):
    """Manifests are written clean-first; a killed job must not lose a condition.

    Sweeping in file order would complete every clean answer before any blur
    one, so a walltime kill leaves an unpaired cache. Question-major order
    makes partial progress a set of complete questions instead.
    """
    from mpvs.data.manifests import write_jsonl_atomic
    from mpvs.inference import load_variants

    variants = make_variants(tmp_path, count=4)
    manifest = tmp_path / "variants.jsonl"
    write_jsonl_atomic(manifest, [v.to_dict() for v in variants])

    loaded = load_variants(manifest)
    assert len(loaded) == len(variants)

    # Truncating the sweep must still leave whole questions behind.
    prefix = loaded[:4]
    by_question = {}
    for variant in prefix:
        by_question.setdefault(variant.assigned.record.question_id, set()).add(
            variant.corruption.kind
        )
    assert all(kinds == {"clean", "darkness"} for kinds in by_question.values())
    assert len(by_question) == 2


def test_limit_caps_new_generations_not_variants_examined(tmp_path):
    """Chunked resumption depends on this: the cap must count new work only."""
    variants = make_variants(tmp_path, count=5)   # 10 variants
    path = tmp_path / "cache.jsonl"
    common = dict(
        variants=variants,
        image_root=tmp_path,
        candidate_id="c",
        effective_signature="sig",
        model_spec=MODEL_SPEC,
        evaluation=EvaluationSpec(),
        generate=lambda i, q: "yes",
        log=lambda _m: None,
    )
    first = run_candidate(cache=PredictionCache(path), max_generated=4, **common)
    assert first.generated == 4

    # A second identical call must advance rather than re-examine the prefix
    # and generate nothing.
    second = run_candidate(cache=PredictionCache(path), max_generated=4, **common)
    assert second.generated == 4
    assert second.cached == 4

    third = run_candidate(cache=PredictionCache(path), max_generated=4, **common)
    assert third.generated == 2          # only 2 remain
    assert len(PredictionCache(path)) == 10
