"""Resumable, append-only prediction cache.

A cluster job gets killed by its walltime. Without a cache that survives that,
every kill throws away hours of GPU time. This cache is append-only JSONL with
an fsync, so a job that dies mid-sweep loses at most the record it was writing.

Cache keys are complete by construction. `AGENTS.md` requires the key to cover
the model and processor revisions, the realized quantization state, the image
transformation, the prompt, and the decoding settings. An incomplete key would
silently serve one configuration's answers for another, which is the kind of
bug that invalidates a study without ever raising an error, so `CacheKeyFields`
validates that none of those parts is missing or empty.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

from mpvs.data.manifests import canonical_json

CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CacheKeyFields:
    """Every input that can change an answer. All fields are required."""

    model_id: str
    model_revision: str
    processor_revision: str
    candidate_id: str
    effective_configuration_signature: str
    corruption_signature: str
    evaluation_signature: str
    source_image_sha256: str
    manifest_sha256: str
    runtime_signature: str
    variant_id: str

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"cache key field {name!r} must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def digest(self) -> str:
        payload = {"schema_version": CACHE_SCHEMA_VERSION, **self.to_dict()}
        return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


class PredictionCache:
    """Append-only JSONL store keyed by `CacheKeyFields.digest`."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._keys: set[str] = set()
        self._truncated_lines = 0
        self._load_existing()

    def _load_existing(self) -> None:
        """Index the keys already present, tolerating one torn trailing line.

        A job killed mid-write can leave a partial final line. That line is
        dropped and re-run rather than treated as corruption of the whole file.
        """
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as handle:
            lines = handle.readlines()
        for index, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                if index == len(lines) - 1:
                    self._truncated_lines = 1
                    continue
                raise ValueError(
                    f"corrupt cache entry at {self.path}:{index + 1}; "
                    "this is not a torn trailing line and must be investigated"
                )
            key = row.get("cache_key")
            if key:
                self._keys.add(key)
        if self._truncated_lines:
            self._rewrite_without_torn_tail(lines)

    def _rewrite_without_torn_tail(self, lines: list[str]) -> None:
        keep = lines[:-1]
        temporary = self.path.with_suffix(self.path.suffix + ".repair")
        temporary.write_text("".join(keep), encoding="utf-8")
        temporary.replace(self.path)

    @property
    def truncated_lines(self) -> int:
        """How many torn lines were dropped when the cache was opened."""
        return self._truncated_lines

    def __len__(self) -> int:
        return len(self._keys)

    def has(self, key: CacheKeyFields | str) -> bool:
        digest = key if isinstance(key, str) else key.digest
        return digest in self._keys

    def append(self, key: CacheKeyFields, payload: dict[str, Any]) -> str:
        """Durably append one prediction. Returns the cache key digest."""
        digest = key.digest
        if digest in self._keys:
            return digest
        row = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "cache_key": digest,
            "key_fields": key.to_dict(),
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(canonical_json(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._keys.add(digest)
        return digest

    def read_all(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return iter(())
        return self._iter_rows()

    def _iter_rows(self) -> Iterator[dict[str, Any]]:
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    yield json.loads(stripped)
