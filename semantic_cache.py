"""Semantic answer cache in Redis: answer a repeated question without calling the model.

"What can you help me with?" and "What things can you help me with?" are
different strings but the same question. The cache embeds each question, and a new question whose
vector is within `distance_threshold` (cosine distance) of a cached one gets the
cached answer: no model call, no tokens, one embedding call and a Redis lookup.

Choosing the threshold (measured with text-embedding-3-small, cached question
"What can you help me with?"):
    "What things can you help me with?"   0.109   hit at 0.15
    "How can you help me?"                0.201   miss
    "What can you do for me?"             0.307   miss
    "Can you help me write an email?"     0.461   miss: a different request
A wrong cached answer is worse than a cache miss, so the default (0.15) is strict.

Storage is redisvl's SemanticCache: one Redis hash per entry plus a vector index
(Redis 8 or Redis Stack, which include the query engine).

What gets cached, and why so little:
- Only the first message of a chat. A follow-up ("and tomorrow?") means nothing
  without the conversation before it, so its answer cannot be reused.
- Only answers that used no tools. A tool call has a side effect (a saved memory,
  an email) that a cached reply would silently skip.
- Never a question that looks like it holds a secret or contact details: the
  model sees those redacted, but the cache would store the raw text.

Who can get a cached answer:
- Only the user who caused it (`user_id` tag). Answers use that user's saved
  memories, so sharing them across users would leak one person's facts to another.
- Only on the same day (`day` tag). The system prompt includes today's date.
- A new saved memory can change an answer, so `forget_user` drops the user's
  entries whenever Maya calls `remember`.
"""

import re
from collections.abc import Callable
from datetime import date
from typing import Protocol

from redisvl.extensions.cache.llm import SemanticCache
from redisvl.query import FilterQuery
from redisvl.query.filter import Tag
from redisvl.utils.vectorize import CustomVectorizer

from tools import SECRET_PATTERN

_PRIVATE = re.compile(r"[^@\s]+@[^@\s]+\.\w+|\d[\d -]{10,}\d")   # an email address, a card or phone number


def normalize(question: str) -> str:
    """Case, spacing and end punctuation never change the meaning, so they never cause a miss."""
    return " ".join(question.lower().split()).rstrip("?!. ")


def cacheable_question(question: str) -> bool:
    return not (SECRET_PATTERN.search(question) or _PRIVATE.search(question))


class AnswerCache(Protocol):
    def lookup(self, user_id: str, question: str) -> str | None: ...
    def save(self, user_id: str, question: str, answer: str) -> None: ...
    def forget_user(self, user_id: str) -> None: ...


class RedisAnswerCache:
    """AnswerCache backed by a redisvl SemanticCache."""

    def __init__(self, redis_url: str, embed: Callable[[str], list[float]], *,
                 distance_threshold: float = 0.15, ttl_s: int = 86_400, name: str = "maya-answers"):
        self._cache = SemanticCache(
            name=name,
            redis_url=redis_url,
            vectorizer=CustomVectorizer(embed=embed),
            distance_threshold=distance_threshold,
            ttl=ttl_s,
            filterable_fields=[{"name": "user_id", "type": "tag"}, {"name": "day", "type": "tag"}],
        )

    @staticmethod
    def _today() -> str:
        return date.today().isoformat()

    def lookup(self, user_id: str, question: str) -> str | None:
        hits = self._cache.check(
            prompt=normalize(question), num_results=1, return_fields=["response"],
            filter_expression=(Tag("user_id") == user_id) & (Tag("day") == self._today()))
        return hits[0]["response"] if hits else None

    def save(self, user_id: str, question: str, answer: str) -> None:
        self._cache.store(prompt=normalize(question), response=answer, filters={"user_id": user_id, "day": self._today()})

    def forget_user(self, user_id: str) -> None:
        index = self._cache.index
        while keys := [doc["id"] for doc in index.query(
                FilterQuery(filter_expression=Tag("user_id") == user_id, return_fields=["id"], num_results=500))]:
            index.drop_keys(keys)

    def clear(self) -> None:
        self._cache.clear()
