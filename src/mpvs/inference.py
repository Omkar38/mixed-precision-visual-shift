"""M3 prediction runner: one candidate, many variants, resumable.

The runner loads a single audited candidate once and sweeps every variant
assigned to it, at batch size 1, writing each parsed answer straight to the
cache. Model loading dominates cost, so a job is organised as one candidate
per process rather than reloading per variant.

Two rules from `AGENTS.md` shape the error handling here:

* Invalid answers count as incorrect. They are model output, stored with
  `parsed=null` and `valid=false`.
* Infrastructure failures are failures to rerun or report, not model answers.
  They are never written to the cache, so a rerun retries them.
"""

from __future__ import annotations

import time
import hashlib
import platform
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Iterable

from mpvs.cache import CacheKeyFields, PredictionCache
from mpvs.corruptions import CorruptionSpec, VariantRecord, apply_corruption
from mpvs.prompting import EvaluationSpec
from mpvs.data.manifests import canonical_json


@dataclass
class RunCounters:
    attempted: int = 0
    cached: int = 0
    generated: int = 0
    valid: int = 0
    invalid: int = 0
    correct: int = 0
    failed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempted": self.attempted,
            "already_cached": self.cached,
            "generated": self.generated,
            "valid_answers": self.valid,
            "invalid_answers": self.invalid,
            "correct_answers": self.correct,
            "infrastructure_failures": self.failed,
        }


def preprocessing_runtime_signature() -> str:
    """Hash versions that can change model input construction or generation."""
    packages = {}
    for name in ("torch", "transformers", "Pillow", "numpy", "bitsandbytes"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    payload = {"python": platform.python_version(), "packages": packages}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def variant_corruption_signature(variant: VariantRecord) -> str:
    return variant.corruption.signature


def load_variants(path: Path) -> list[VariantRecord]:
    """Read a variant manifest, ordered so partial progress stays analysable.

    Manifests are written as lexicographically sorted canonical JSON, which
    groups every `clean` variant ahead of every corrupted one. Sweeping in that
    order means a job killed at 60% has all the clean answers and none of the
    blur ones, which is unpaired and cannot be analysed at all.

    Ordering question-major instead means partial progress is a set of
    *complete* questions, every condition present, which is directly usable.
    """
    from mpvs.data.manifests import read_jsonl

    variants = [VariantRecord.from_dict(row) for row in read_jsonl(Path(path))]
    return sorted(
        variants,
        key=lambda v: (
            v.assigned.record.question_id,
            v.corruption.kind,
            v.corruption.severity_id,
        ),
    )


def build_image(variant: VariantRecord, image_root: Path):
    """Open the source image and apply the declared transform.

    The transform runs before the model processor, matching `transform_stage`
    recorded on every variant, so corruption is never applied to an
    already-resized image.
    """
    from PIL import Image

    source = Path(image_root) / variant.assigned.record.image_relpath
    if not source.is_file():
        raise FileNotFoundError(f"source image missing: {source}")
    with Image.open(source) as handle:
        return apply_corruption(handle, variant.corruption)


def generate_answer(
    model: Any,
    processor: Any,
    device: str,
    image: Any,
    question: str,
    evaluation: EvaluationSpec,
) -> str:
    """One deterministic generation. Returns only the newly generated text."""
    import torch

    prompt = evaluation.prompt.render(question)
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": prompt}],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    # A quantized model's first parameter may be a uint8 Params4bit storage
    # container, so inputs follow the fixed M1 compute policy instead of
    # inferring a dtype from the model.
    inputs = {
        key: value.to(device=device, dtype=torch.float16)
        if value.is_floating_point()
        else value.to(device)
        for key, value in inputs.items()
    }
    prompt_length = int(inputs["input_ids"].shape[-1])
    with torch.inference_mode():
        generated = model.generate(**inputs, **evaluation.decoding.generate_kwargs())
    new_tokens = generated[0][prompt_length:]
    return processor.decode(new_tokens, skip_special_tokens=True)


def run_candidate(
    *,
    variants: Iterable[VariantRecord],
    image_root: Path,
    cache: PredictionCache,
    candidate_id: str,
    effective_signature: str,
    model_spec: dict[str, str],
    evaluation: EvaluationSpec,
    generate: Callable[[Any, str], str],
    manifest_sha256: str = "synthetic-test-manifest",
    runtime_signature: str = "synthetic-test-runtime",
    max_generated: int | None = None,
    progress_every: int = 100,
    log: Callable[[str], None] = print,
) -> RunCounters:
    """Sweep one candidate over its variants, skipping cached work.

    `generate` takes (image, question) and returns raw generated text. It is
    injected so the sweep logic can be tested without a GPU.

    `max_generated` caps *newly generated* answers, not variants examined. That is
    what makes chunked resumption work: calling repeatedly with the same cap
    advances through the manifest instead of re-examining the same prefix and
    generating nothing. It also makes a throughput pilot honest, since a cap
    on variants would quietly shrink once part of the prefix is cached.
    """
    counters = RunCounters()
    started = time.perf_counter()

    if max_generated is not None and max_generated < 0:
        max_generated = None

    for variant in variants:
        if max_generated is not None and counters.generated >= max_generated:
            break
        counters.attempted += 1
        record = variant.assigned.record
        if not record.source_image_sha256:
            raise ValueError(
                f"variant {variant.variant_id} has no source image checksum; "
                "final prediction caches require checksum-verified manifests"
            )
        key = CacheKeyFields(
            model_id=model_spec["model_id"],
            model_revision=model_spec["model_revision"],
            processor_revision=model_spec["processor_revision"],
            candidate_id=candidate_id,
            effective_configuration_signature=effective_signature,
            corruption_signature=variant_corruption_signature(variant),
            evaluation_signature=evaluation.signature,
            source_image_sha256=record.source_image_sha256,
            manifest_sha256=manifest_sha256,
            runtime_signature=runtime_signature,
            variant_id=variant.variant_id,
        )
        if cache.has(key):
            counters.cached += 1
            continue

        try:
            image = build_image(variant, image_root)
            answer_started = time.perf_counter()
            raw = generate(image, record.question)
            elapsed = time.perf_counter() - answer_started
        except Exception as exc:  # infrastructure failure: never cached
            counters.failed += 1
            log(
                f"INFRA FAILURE {variant.variant_id}: {type(exc).__name__}: {exc} "
                "(not cached; rerun will retry)"
            )
            continue

        parsed = evaluation.parser.parse(raw)
        valid = parsed is not None
        correct = bool(valid and parsed == record.label)
        counters.generated += 1
        counters.valid += int(valid)
        counters.invalid += int(not valid)
        counters.correct += int(correct)

        cache.append(
            key,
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
                "raw_generation": raw,
                "parsed": parsed,
                "valid": valid,
                "correct": correct,
                "generation_seconds": elapsed,
            },
        )

        if progress_every and counters.generated % progress_every == 0:
            rate = counters.generated / max(time.perf_counter() - started, 1e-9)
            log(
                f"  {counters.generated} generated "
                f"({counters.cached} cached, {counters.failed} failed) "
                f"| {rate:.2f} answers/s"
            )

    return counters


def throughput_summary(counters: RunCounters, wall_seconds: float) -> dict[str, Any]:
    """Steady-state throughput, which is the number the pilot exists to get."""
    per_answer = wall_seconds / counters.generated if counters.generated else None
    return {
        **counters.to_dict(),
        "wall_seconds": wall_seconds,
        "seconds_per_generated_answer": per_answer,
        "answers_per_hour": (3600.0 / per_answer) if per_answer else None,
    }
