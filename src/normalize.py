"""Offline legal-term normalization.

The roadmap names Legal-BERT for this job. CI must not download that model.
Callers inject a :class:`TermNormalizer`. The default only casefolds and
strips punctuation. :class:`MappingTermNormalizer` stands in for a model:
it rewrites a fixture term and leaves everything else in the default form.
"""

from __future__ import annotations

import string
from typing import Protocol

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


class TermNormalizer(Protocol):
    def normalize(self, text: str) -> str:
        """Return the retrieval form of ``text``."""


class DefaultTermNormalizer:
    """Casefold, drop punctuation, collapse whitespace.

    A hyphen is punctuation, so ``Force-Majeure`` becomes ``forcemajeure``.
    """

    def normalize(self, text: str) -> str:
        folded = text.casefold().translate(_PUNCT_TABLE)
        return " ".join(folded.split())


class MappingTermNormalizer:
    """Rewrite fixture terms. Unmapped text keeps the default form.

    The map is keyed by the default form, so ``Tenant,`` matches ``tenant``.
    """

    def __init__(self, mapping: dict[str, str]) -> None:
        self._mapping = dict(mapping)
        self._fallback = DefaultTermNormalizer()

    def normalize(self, text: str) -> str:
        base = self._fallback.normalize(text)
        return self._mapping.get(base, base)
