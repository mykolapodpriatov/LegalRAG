"""Unit tests for the offline term normalizer.

These tests do not import retrieval, Qdrant, or an embedding model.
"""

from src.normalize import DefaultTermNormalizer, MappingTermNormalizer


def test_default_lowercases_and_strips_punctuation() -> None:
    normalizer = DefaultTermNormalizer()
    assert normalizer.normalize("Hello, world!") == "hello world"
    assert normalizer.normalize("Force-Majeure") == "forcemajeure"
    assert normalizer.normalize("  TENANT  ") == "tenant"


def test_mapping_double_rewrites_a_fixture_term() -> None:
    normalizer = MappingTermNormalizer({"tenant": "lessee"})
    assert normalizer.normalize("Tenant,") == "lessee"
    assert normalizer.normalize("Hello, world!") == "hello world"