"""Cost tracking: what each turn, each chat, each user and the whole app cost.

Token counts come from the provider (UsageMetadataCallbackHandler collects
them per model during a run, including the summarizer's calls). Cost =
tokens x price. Totals live in the same Postgres store as memories:

    ("costs", "thread", user_id) / thread_id   one chat
    ("costs", "user")            / user_id     one user, all time
    ("costs", "global")          / "all"       the whole app, all time
    ("costs", "daily")           / YYYY-MM-DD  the whole app, today (budget cap)

The store has no atomic increment, so updates go through a process lock.
That is exact for one container (this deployment). With several replicas,
move these counters to a SQL table with UPDATE ... SET usd = usd + %s.

Prices are USD per 1M tokens: (input, cached input, output). Check
https://openai.com/api/pricing/ and override with MODEL_PRICES, e.g.
MODEL_PRICES='{"gpt-5.4-nano": [0.2, 0.02, 1.25]}'. Embeddings for saved
memories are not counted (fractions of a cent).
"""

import json
import os
import threading
from dataclasses import asdict, dataclass
from datetime import date

from langgraph.store.base import BaseStore

from observability import log

DEFAULT_PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-5.4-mini": (0.75, 0.075, 4.50),    # openai.com/api/pricing, checked 2026-12-01
}

_lock = threading.Lock()
_warned: set[str] = set()


@dataclass
class Usage:
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    turns: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(*(a + b for a, b in zip(asdict(self).values(), asdict(other).values())))

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


def prices() -> dict[str, tuple[float, float, float]]:
    table = dict(DEFAULT_PRICES)
    if raw := os.getenv("MODEL_PRICES"):
        table.update({k: tuple(v) for k, v in json.loads(raw).items()})
    return table


def price_for(model_name: str) -> tuple[float, float, float] | None:
    """Longest matching prefix, so 'gpt-5.4-mini-2026-03-17' uses 'gpt-5.4-mini'."""
    name = model_name.split(":")[-1]
    matches = [k for k in prices() if name.startswith(k)]
    return prices()[max(matches, key=len)] if matches else None


def turn_usage(usage_metadata: dict) -> Usage:
    """Convert UsageMetadataCallbackHandler.usage_metadata ({model: usage}) into one priced Usage."""
    total = Usage(turns=1)
    for model_name, u in usage_metadata.items():
        inp, out = u.get("input_tokens", 0), u.get("output_tokens", 0)
        cached = (u.get("input_token_details") or {}).get("cache_read", 0) or 0
        usd = 0.0
        if (p := price_for(model_name)) is not None:
            usd = ((inp - cached) * p[0] + cached * p[1] + out * p[2]) / 1_000_000
        elif model_name not in _warned:
            _warned.add(model_name)
            log.warning("cost.unknown_model", model=model_name, hint="add it to MODEL_PRICES")
        total = total + Usage(inp, cached, out, usd, 0)
    return total


def _read(store: BaseStore, namespace: tuple, key: str) -> Usage:
    item = store.get(namespace, key)
    return Usage(**item.value) if item else Usage()


def record(store: BaseStore, user_id: str, thread_id: str, turn: Usage) -> None:
    """Add one turn to the chat, user, all-time and today's totals."""
    targets = [(("costs", "thread", user_id), thread_id), (("costs", "user"), user_id),
               (("costs", "global"), "all"), (("costs", "daily"), date.today().isoformat())]
    with _lock:
        for namespace, key in targets:
            store.put(namespace, key, asdict(_read(store, namespace, key) + turn), index=False)


def chat_cost(store: BaseStore, user_id: str, thread_id: str) -> Usage:
    return _read(store, ("costs", "thread", user_id), thread_id)


def user_cost(store: BaseStore, user_id: str) -> Usage:
    return _read(store, ("costs", "user"), user_id)


def global_cost(store: BaseStore) -> Usage:
    return _read(store, ("costs", "global"), "all")


def today_cost(store: BaseStore) -> Usage:
    return _read(store, ("costs", "daily"), date.today().isoformat())


def top_users(store: BaseStore, limit: int = 10) -> list[tuple[str, Usage]]:
    items = store.search(("costs", "user"), limit=1000)
    ranked = sorted(((i.key, Usage(**i.value)) for i in items), key=lambda x: x[1].usd, reverse=True)
    return ranked[:limit]
