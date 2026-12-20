"""Offline faithfulness judge. No network client is imported."""

import inspect
import json

from src.judge import (
    CACHE_FILENAME,
    CachedFaithfulnessJudge,
    FakeFaithfulnessJudge,
    faithfulness_cache_key,
)


def test_fake_score_is_written_to_the_json_cache(tmp_path) -> None:
    judge = CachedFaithfulnessJudge(
        FakeFaithfulnessJudge(0.5, "fake-judge-v1"),
        tmp_path,
    )
    score, model_id = judge.score("who pays?", "the tenant", "rent clause")
    assert score == 0.5
    assert model_id == "fake-judge-v1"

    stored = json.loads((tmp_path / CACHE_FILENAME).read_text(encoding="utf-8"))
    assert len(stored) == 1
    row = next(iter(stored.values()))
    assert row == {"score": 0.5, "model_id": "fake-judge-v1"}


def test_same_model_id_reuses_the_stored_score(tmp_path) -> None:
    CachedFaithfulnessJudge(FakeFaithfulnessJudge(0.5, "m1"), tmp_path).score("q", "a", "c")
    flipped = FakeFaithfulnessJudge(0.25, "m1")
    score, model_id = CachedFaithfulnessJudge(flipped, tmp_path).score("q", "a", "c")
    assert score == 0.5
    assert model_id == "m1"
    assert flipped.calls == 1


def test_a_different_model_id_does_not_reuse_the_score(tmp_path) -> None:
    CachedFaithfulnessJudge(FakeFaithfulnessJudge(0.5, "m1"), tmp_path).score("q", "a", "c")
    score, model_id = CachedFaithfulnessJudge(FakeFaithfulnessJudge(0.25, "m2"), tmp_path).score(
        "q", "a", "c"
    )
    assert score == 0.25
    assert model_id == "m2"
    first = faithfulness_cache_key(question="q", answer="a", context="c", resolved_model_id="m1")
    second = faithfulness_cache_key(question="q", answer="a", context="c", resolved_model_id="m2")
    assert first != second


def test_judge_module_does_not_mention_a_network_client() -> None:
    import src.judge as judge

    source = inspect.getsource(judge)
    for name in ("httpx", "requests", "anthropic", "urllib", "socket"):
        assert name not in source
