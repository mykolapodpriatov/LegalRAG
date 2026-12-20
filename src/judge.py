"""Offline faithfulness judge.

The live model is not part of this module. A caller supplies a judge. CI
supplies :class:`FakeFaithfulnessJudge`, which returns a fixed score and does
not call a network.

The cache follows the extract-regress shape. The backend is called once so the
resolved model id is known, and only then is the JSON cache consulted. The key
is a hash of the question, the answer, the context, and that model id, so a
different model does not reuse an old score. On a hit the stored score wins
and the score from the call just made is discarded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Protocol

CACHE_FILENAME = "faithfulness.json"


class FaithfulnessJudge(Protocol):
    def score(self, question: str, answer: str, context: str) -> tuple[float, str]:
        """Return ``(score, resolved_model_id)``."""


class FakeFaithfulnessJudge:
    """Stand-in for a model. The score and the model id are fixed."""

    def __init__(self, score: float, model_id: str = "fake-judge") -> None:
        self.score_value = score
        self.model_id = model_id
        self.calls = 0

    def score(self, question: str, answer: str, context: str) -> tuple[float, str]:
        self.calls += 1
        return self.score_value, self.model_id


def faithfulness_cache_key(
    *,
    question: str,
    answer: str,
    context: str,
    resolved_model_id: str,
) -> str:
    """Hash the inputs with the resolved model id.

    JSON encoding keeps the field boundaries fixed, so a character that
    appears inside one field cannot glue two different tuples into one key.
    """
    payload = json.dumps(
        [question, answer, context, resolved_model_id],
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class FaithfulnessCache:
    """JSON file of scores. The key already contains the resolved model id."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.cache_dir = Path(cache_dir)
        self.path = self.cache_dir / CACHE_FILENAME
        self._data: dict[str, dict[str, object]] = {}
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._data = {str(key): value for key, value in raw.items()}
        self._loaded = True

    def get(self, key: str) -> float | None:
        self._ensure_loaded()
        row = self._data.get(key)
        if row is None:
            return None
        return float(row["score"])

    def set(self, key: str, score: float, model_id: str) -> None:
        self._ensure_loaded()
        self._data[key] = {"score": score, "model_id": model_id}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        ordered = {key: self._data[key] for key in sorted(self._data)}
        self.path.write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")


class CachedFaithfulnessJudge:
    """Cache a judge. The backend still runs, so the model id is known."""

    def __init__(self, backend: FaithfulnessJudge, cache_dir: Path | str) -> None:
        self.backend = backend
        self.cache = FaithfulnessCache(cache_dir)

    def score(self, question: str, answer: str, context: str) -> tuple[float, str]:
        live_score, model_id = self.backend.score(question, answer, context)
        key = faithfulness_cache_key(
            question=question,
            answer=answer,
            context=context,
            resolved_model_id=model_id,
        )
        cached = self.cache.get(key)
        if cached is not None:
            return cached, model_id
        self.cache.set(key, live_score, model_id)
        return live_score, model_id
