"""Frozen prompt, decoding, and answer-parsing contract for M3.

Everything in this module is part of the experimental protocol. Changing any
field changes the cache signature, which invalidates every cached prediction
made under the previous settings. That is deliberate: a silent prompt or
decoding change would otherwise mix incomparable answers in one analysis.

Parsing is strict. The model must emit `yes` or `no` as its first word.
Anything else is an invalid answer, and the protocol counts invalid answers as
incorrect rather than discarding them.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from typing import Any

from mpvs.data.manifests import canonical_json

LABELS = ("yes", "no")

# First alphabetic word of the generated text, lowercased.
_FIRST_WORD = re.compile(r"[a-zA-Z]+")


@dataclass(frozen=True)
class PromptSpec:
    """The exact instruction wrapped around every dataset question."""

    template: str = "{question} Answer yes or no."
    prompt_id: str = "yesno-v1"

    def render(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("question must be a non-empty string")
        return self.template.format(question=question)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DecodingSpec:
    """Deterministic generation settings. Sampling is never enabled."""

    max_new_tokens: int = 4
    do_sample: bool = False
    num_beams: int = 1
    decoding_id: str = "greedy-4tok-v1"

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if self.do_sample:
            raise ValueError("sampling is not permitted; decoding must be deterministic")
        if self.num_beams != 1:
            raise ValueError("beam search is not part of the frozen protocol")

    def generate_kwargs(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.do_sample,
            "num_beams": self.num_beams,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParserSpec:
    """Strict first-word parser. Kept explicit so its version is cacheable."""

    parser_id: str = "strict-first-word-v1"

    def parse(self, generated_text: str) -> str | None:
        """Return 'yes', 'no', or None when the answer is unparseable."""
        if generated_text is None:
            return None
        match = _FIRST_WORD.search(generated_text)
        if match is None:
            return None
        word = match.group(0).lower()
        return word if word in LABELS else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationSpec:
    """The complete, hashable description of how one answer was produced."""

    prompt: PromptSpec = PromptSpec()
    decoding: DecodingSpec = DecodingSpec()
    parser: ParserSpec = ParserSpec()

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt.to_dict(),
            "decoding": self.decoding.to_dict(),
            "parser": self.parser.to_dict(),
        }

    @property
    def signature(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()
