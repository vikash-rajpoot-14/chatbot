"""RedisAnswerCache against a real Redis with the query engine (Redis 8 or Redis Stack).

Skipped unless REDIS_URL is set, e.g.:
    docker run -d --rm -p 6379:6379 redis:8
    REDIS_URL=redis://localhost:6379 uv run pytest tests/test_semantic_cache.py
Embeddings are a fixed table, so the test is offline and deterministic.
"""

import os
import uuid

import pytest

from semantic_cache import RedisAnswerCache, cacheable_question

REDIS_URL = os.getenv("REDIS_URL")
pytestmark = pytest.mark.skipif(not REDIS_URL, reason="needs REDIS_URL pointing at Redis 8 / Redis Stack")

VECTORS = {                                                  # keys are normalize()d questions
    "what can you do": [1.0, 0.0, 0.0, 0.0],
    "what are you able to do": [0.99, 0.12, 0.0, 0.0],      # a paraphrase: cosine distance ~0.007
    "what is the weather today": [0.0, 1.0, 0.0, 0.0],      # unrelated: distance 1
}


def fake_embed(text: str) -> list[float]:
    return VECTORS.get(text, [0.0, 0.0, 0.0, 1.0])


@pytest.fixture
def cache():
    c = RedisAnswerCache(REDIS_URL, fake_embed, distance_threshold=0.15, ttl_s=60,
                         name=f"maya-test-{uuid.uuid4().hex[:8]}")
    yield c
    c._cache.delete()                                       # drop the test index and its keys


def test_paraphrase_hits_unrelated_misses(cache):
    cache.save("vikash", "what can you do?", "Chat, remember things, send emails.")
    assert cache.lookup("vikash", "What are you able to do?") == "Chat, remember things, send emails."
    assert cache.lookup("vikash", "what is the weather today?") is None


def test_entries_are_private_to_their_user(cache):
    cache.save("vikash", "what can you do?", "answer for vikash")
    assert cache.lookup("someone-else", "what can you do?") is None


def test_forget_user_drops_only_that_user(cache):
    cache.save("vikash", "what can you do?", "a")
    cache.save("alice", "what can you do?", "b")
    cache.forget_user("vikash")
    assert cache.lookup("vikash", "what can you do?") is None
    assert cache.lookup("alice", "what can you do?") == "b"


def test_private_questions_are_not_cacheable():
    assert cacheable_question("what can you do?")
    assert not cacheable_question("email bob@example.com for me")
    assert not cacheable_question("my api key is sk-123")
    assert not cacheable_question("card 4111 1111 1111 1111")
