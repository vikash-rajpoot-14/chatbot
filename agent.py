"""The agent: a factory plus the per-turn helpers the UI calls.

build_agent() takes every dependency as an argument and creates nothing at
import time. The app passes Postgres and the real model. Tests pass a scripted
model and in-memory storage. Evals pass the real model and in-memory storage.
"""

import time
import uuid
from collections.abc import Iterator
from datetime import date
from typing import NotRequired

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.messages import AIMessage, HumanMessage
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore

from costs import Usage, turn_usage
from observability import log
from tools import Context, draft_email, remember

SYSTEM_PROMPT = """You are Maya, a friendly and concise personal assistant.
- Use the user's saved memories when they are relevant.
- Call `remember` for useful, lasting facts the user shares about themselves.
  Never save passwords, secrets or payment details.
- When asked to write or send an email, call `draft_email`. The recipient is chosen
  by the user in the app, so do not ask for an address. Never say an email was sent:
  the user reviews the draft and clicks Send in the app.
- If you do not know something, say so instead of guessing."""


class ChatState(AgentState):
    pending_email: NotRequired[dict | None]


class PromptWithMemories(AgentMiddleware):
    """System prompt plus up to ten saved facts for this user."""

    def wrap_model_call(self, request, handler):
        namespace = ("memories", request.runtime.context.user_id)
        items = request.runtime.store.search(namespace, limit=10)
        facts = "\n".join(f"- {item.value['fact']}" for item in items) or "No saved memories yet."
        prompt = f"{SYSTEM_PROMPT}\n\nToday is {date.today():%A, %d %B %Y}.\n\nSaved memories:\n{facts}"
        return handler(request.override(system_prompt=prompt))


def build_agent(
    model: BaseChatModel,
    *,
    checkpointer: BaseCheckpointSaver,
    store: BaseStore,
    email_enabled: bool = True,
    fallback_model: BaseChatModel | None = None,
):
    middleware = [
        PromptWithMemories(),
        PIIMiddleware("email", strategy="redact"),             # addresses never reach the model
        PIIMiddleware("credit_card", strategy="mask"),
        PIIMiddleware("employee_id", detector=r"EMP-\d{4}", strategy="hash"),
        ModelCallLimitMiddleware(run_limit=6, exit_behavior="end"),   # no runaway loops on your bill
        ToolCallLimitMiddleware(run_limit=6),
        SummarizationMiddleware(model=model, trigger=("tokens", 4000), keep=("messages", 10)),
    ]
    if fallback_model is not None:
        middleware.append(ModelFallbackMiddleware(fallback_model))   # survive a provider outage
    return create_agent(
        model=model,
        name="maya",
        tools=[remember, draft_email] if email_enabled else [remember],
        middleware=middleware,
        checkpointer=checkpointer,
        store=store,
        context_schema=Context,
        state_schema=ChatState,
    )


# ---------------------------------------------------------------------------
# Per-turn helpers (used by main.py; no Streamlit in here so they are testable)
# ---------------------------------------------------------------------------


def thread_config(user_id: str, thread_id: str, *, run_id: str | None = None, env: str = "dev",
                  callbacks: list | None = None) -> dict:
    """Thread ids are scoped by user, so nobody can open someone else's chat by guessing an id."""
    config: dict = {
        "configurable": {"thread_id": f"{user_id}:{thread_id}"},
        "run_name": "maya-chat",
        "tags": [f"env:{env}"],
        "metadata": {"user_id": user_id, "thread_id": thread_id, "env": env},   # filterable in LangSmith
    }
    if run_id:
        config["run_id"] = run_id
    if callbacks:
        config["callbacks"] = callbacks
    return config


def stream_reply(agent, message: str, ctx: Context, thread_id: str, run_id: str, env: str = "dev",
                 result: dict | None = None) -> Iterator[str]:
    """Yield the answer token by token.

    When the turn ends, its priced token usage is logged and, if `result` is
    given, stored in result["usage"] (a generator cannot return a value to
    st.write_stream, so the caller passes a dict to receive it).
    """
    usage = UsageMetadataCallbackHandler()
    config = thread_config(ctx.user_id, thread_id, run_id=run_id, env=env, callbacks=[usage])
    started = time.perf_counter()
    for token, meta in agent.stream({"messages": [{"role": "user", "content": message}]},
                                    config, context=ctx, stream_mode="messages"):
        # Only the agent's own model node; the summarizer also calls the model.
        if meta.get("langgraph_node") == "model" and isinstance(token, AIMessage) and token.text:
            yield token.text
    turn: Usage = turn_usage(usage.usage_metadata)
    if result is not None:
        result["usage"] = turn
    log.info("chat.done", user_id=ctx.user_id, thread_id=thread_id, run_id=run_id,
             latency_ms=int((time.perf_counter() - started) * 1000), input_tokens=turn.input_tokens,
             cached_tokens=turn.cached_tokens, output_tokens=turn.output_tokens, cost_usd=round(turn.usd, 6))


def load_state(agent, user_id: str, thread_id: str) -> dict:
    return agent.get_state(thread_config(user_id, thread_id)).values


def visible_history(state: dict) -> list[dict]:
    """The chat bubbles to show: user and assistant text, without tool calls or summaries."""
    out = []
    for m in state.get("messages", []):
        if m.additional_kwargs.get("lc_source") == "summarization":
            continue
        if isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.text})
        elif isinstance(m, AIMessage) and m.text and not m.tool_calls:
            out.append({"role": "assistant", "content": m.text})
    return out


def clear_pending_email(agent, user_id: str, thread_id: str) -> None:
    agent.update_state(thread_config(user_id, thread_id), {"pending_email": None})


# --- conversations list and daily quota, kept in the same store --------------


def save_thread_title(store: BaseStore, user_id: str, thread_id: str, first_message: str) -> None:
    namespace = ("threads", user_id)
    if store.get(namespace, thread_id) is None:
        store.put(namespace, thread_id, {"title": first_message[:40], "created": time.time()}, index=False)


def list_threads(store: BaseStore, user_id: str) -> list[tuple[str, str]]:
    items = store.search(("threads", user_id), limit=50)
    items.sort(key=lambda i: i.value.get("created", 0), reverse=True)
    return [(i.key, i.value["title"]) for i in items]


def take_quota(store: BaseStore, user_id: str, limit: int) -> bool:
    """Count one message for today. False once the user hit the daily limit."""
    namespace, key = ("usage", user_id), date.today().isoformat()
    item = store.get(namespace, key)
    used = item.value["count"] if item else 0
    if used >= limit:
        return False
    store.put(namespace, key, {"count": used + 1}, index=False)
    return True


def new_id() -> str:
    return uuid.uuid4().hex[:12]
