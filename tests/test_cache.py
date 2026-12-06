import json

import pytest

from mpvs.cache import CacheKeyFields, PredictionCache


def key(**overrides):
    fields = dict(
        model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        model_revision="482adb53",
        processor_revision="482adb53",
        candidate_id="v-nf4_c-fp16_l-nf4",
        effective_configuration_signature="sig-a",
        corruption_signature="corr-a",
        evaluation_signature="eval-a",
        source_image_sha256="a" * 64,
        manifest_sha256="b" * 64,
        runtime_signature="runtime-a",
        variant_id="q1::clean::s0",
    )
    fields.update(overrides)
    return CacheKeyFields(**fields)


@pytest.mark.parametrize(
    "field",
    [
        "candidate_id",
        "effective_configuration_signature",
        "corruption_signature",
        "evaluation_signature",
        "model_revision",
        "source_image_sha256",
        "manifest_sha256",
        "runtime_signature",
    ],
)
def test_every_key_component_is_required(field):
    """An incomplete key would serve one configuration's answers for another."""
    with pytest.raises(ValueError):
        key(**{field: ""})


@pytest.mark.parametrize(
    "field,value",
    [
        ("candidate_id", "v-fp16_c-fp16_l-fp16"),
        ("effective_configuration_signature", "sig-b"),
        ("corruption_signature", "corr-b"),
        ("evaluation_signature", "eval-b"),
        ("variant_id", "q1::darkness::s1"),
        ("model_revision", "deadbeef"),
        ("source_image_sha256", "c" * 64),
        ("manifest_sha256", "d" * 64),
        ("runtime_signature", "runtime-b"),
    ],
)
def test_changing_any_component_changes_the_digest(field, value):
    assert key().digest != key(**{field: value}).digest


def test_append_is_idempotent_and_resumes(tmp_path):
    path = tmp_path / "cache.jsonl"
    cache = PredictionCache(path)
    assert len(cache) == 0

    cache.append(key(), {"parsed": "yes", "correct": True})
    cache.append(key(), {"parsed": "no", "correct": False})  # same key: ignored
    assert len(cache) == 1

    reopened = PredictionCache(path)
    assert len(reopened) == 1
    assert reopened.has(key())
    rows = list(reopened.read_all())
    assert rows[0]["parsed"] == "yes"


def test_torn_trailing_line_is_dropped_not_fatal(tmp_path):
    """A walltime kill mid-write must cost one record, not the whole cache."""
    path = tmp_path / "cache.jsonl"
    cache = PredictionCache(path)
    cache.append(key(), {"parsed": "yes"})
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"cache_key": "half-written", "par')

    recovered = PredictionCache(path)
    assert recovered.truncated_lines == 1
    assert len(recovered) == 1
    assert recovered.has(key())
    # The repaired file must still be valid JSONL.
    for line in path.read_text(encoding="utf-8").splitlines():
        json.loads(line)


def test_corruption_in_the_middle_is_fatal(tmp_path):
    """Only a torn *trailing* line is recoverable; anything else is a real bug."""
    path = tmp_path / "cache.jsonl"
    cache = PredictionCache(path)
    cache.append(key(), {"parsed": "yes"})
    cache.append(key(variant_id="q2::clean::s0"), {"parsed": "no"})
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(["{broken", *lines]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        PredictionCache(path)
