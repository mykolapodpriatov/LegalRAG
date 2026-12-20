"""Pure helpers for a bounded in-session query history.

Extracted from the Streamlit UI so eviction can be unit-tested without a
Streamlit runtime.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypeVar

T = TypeVar("T")

DEFAULT_HISTORY_CAP = 20


def push_history(history: Sequence[T], item: T, cap: int = DEFAULT_HISTORY_CAP) -> list[T]:
    """Append ``item`` and drop the oldest entries once past ``cap``.

    Returns a new list; ``history`` is not mutated. When ``cap`` is 0 or
    negative the result is empty.
    """
    if cap <= 0:
        return []
    updated = [*history, item]
    return updated[-cap:]


def shown_answer(
    previous: Mapping[str, Any] | None,
    *,
    query: str,
    answer: str,
    sources: Sequence[Any],
) -> dict[str, Any]:
    """Keep the answer on screen when a follow-up retrieves no passages.

    An empty passage list must not replace a shown answer. The previous
    answer is returned with ``retrieval_empty`` set. A turn that did
    retrieve passages replaces the shown answer and clears the flag.
    With nothing on screen yet, the new answer is returned as-is.
    """
    passages = list(sources)
    if not passages:
        previous_answer = ""
        if previous is not None:
            previous_answer = str(previous.get("answer") or "").strip()
        if previous is not None and previous_answer:
            return {
                "query": query,
                "answer": previous.get("answer"),
                "sources": list(previous.get("sources") or []),
                "retrieval_empty": True,
            }
        return {
            "query": query,
            "answer": answer,
            "sources": [],
            "retrieval_empty": True,
        }
    return {
        "query": query,
        "answer": answer,
        "sources": passages,
        "retrieval_empty": False,
    }
