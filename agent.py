"""The agent: a factory plus the per-turn helpers the UI calls.

build_agent() takes every dependency as an argument and creates nothing at
import time. The app passes Postgres and the real model. Tests pass a scripted
model and in-memory storage. Evals pass the real model and in-memory storage.
"""

import time
import uuid
from collections.abc import Iterator
from datetime import date
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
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
from langgraph.types import Command

from costs import Usage, turn_usage
from observability import log
from semantic_cache import AnswerCache, cacheable_question
from tools import Context, Mailer, make_send_email, remember

SYSTEM_PROMPT = """You are Maya, a friendly and concise personal assistant.
- Use the user's saved memories when they are relevant.
- Call `remember` for useful, lasting facts the user shares about themselves.
  Never save passwords, secrets or payment details.
- When asked to write or send an email, call `send_email` with a subject and body.
  The recipient is chosen by the user in the app, so do not ask for an address.
  The app asks the user to approve, edit or cancel it first. Only say an email was
  sent when the tool result says "Email sent"; if the user cancelled, accept that.
- If you do not know something, say so instead of guessing."""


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
    mailer: Mailer | None = None,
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
    tools = [remember]
    if mailer is not None:
        tools.append(make_send_email(mailer))
        # Pause before every send so the user can approve, edit or cancel it. With no
        # recipient there is nothing to review: the tool itself refuses and says why.
        middleware.append(HumanInTheLoopMiddleware(interrupt_on={
            "send_email": {
                "allowed_decisions": ["approve", "edit", "reject"],
                "when": lambda request: bool(request.runtime.context.recipient_email.strip()),
            },
        }))
    return create_agent(
        model=model,
        name="maya",
        tools=tools,
        middleware=middleware,
        checkpointer=checkpointer,
        store=store,
        context_schema=Context,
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
                 result: dict | None = None, cache: AnswerCache | None = None) -> Iterator[str]:
    """Yield the answer to a new user message token by token.

    With a semantic cache, the first question of a chat is looked up before the model
    is called, and a fresh answer is stored after (see semantic_cache.py for the rules).
    result["cache_hit"] says which happened.
    """
    result = result if result is not None else {}
    config = thread_config(ctx.user_id, thread_id)
    first_turn = not agent.get_state(config).values.get("messages")
    use_cache = cache is not None and first_turn and cacheable_question(message)

    if use_cache and (cached := _cache_call(cache.lookup, ctx.user_id, message)) is not None:
        # Write the exchange into the chat as if the model had answered, so history and follow-ups work.
        agent.update_state(config, {"messages": [
            HumanMessage(message),
            AIMessage(cached, response_metadata={"semantic_cache": "hit"}),
        ]})
        result.update(usage=Usage(), cache_hit=True)
        log.info("chat.done", user_id=ctx.user_id, thread_id=thread_id, run_id=run_id, cache_hit=True, cost_usd=0)
        yield cached
        return

    result["cache_hit"] = False
    yield from _stream(agent, {"messages": [{"role": "user", "content": message}]}, ctx, thread_id,
                       run_id, env, result)
    if cache is None:
        return
    state = agent.get_state(config)
    turn = _current_turn(state.values.get("messages", []))
    tools_used = {call["name"] for m in turn if isinstance(m, AIMessage) for call in m.tool_calls}
    if "remember" in tools_used:
        _cache_call(cache.forget_user, ctx.user_id)     # a new memory can change earlier answers
    answer = turn[-1].text if turn and isinstance(turn[-1], AIMessage) else ""
    if use_cache and not tools_used and not state.interrupts and answer:
        _cache_call(cache.save, ctx.user_id, message, answer)


def _current_turn(messages: list) -> list:
    """The messages after the last user message: this turn's tool calls and answer."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i + 1:]
    return []


def _cache_call(fn, *args):
    """The cache is an optimisation: if Redis is down, log it and answer without it."""
    try:
        return fn(*args)
    except Exception as error:           # redis.exceptions.* and network errors
        log.warning("semantic_cache.unavailable", op=fn.__name__, error=type(error).__name__)
        return None


def resume_email(agent, decision: dict, ctx: Context, thread_id: str, run_id: str, env: str = "dev",
                 result: dict | None = None) -> Iterator[str]:
    """Answer the paused send_email call and yield Maya's follow-up token by token.

    decision is one HumanInTheLoopMiddleware decision:
      {"type": "approve"}
      {"type": "edit", "edited_action": {"name": "send_email", "args": {"subject": ..., "body": ...}}}
      {"type": "reject", "message": "why"}
    """
    yield from _stream(agent, Command(resume={"decisions": [decision]}), ctx, thread_id, run_id, env, result)


def _stream(agent, graph_input, ctx: Context, thread_id: str, run_id: str, env: str,
            result: dict | None) -> Iterator[str]:
    """Yield the answer token by token.

    When the turn ends, its priced token usage is logged and, if `result` is
    given, stored in result["usage"] (a generator cannot return a value to
    st.write_stream, so the caller passes a dict to receive it).
    """
    usage = UsageMetadataCallbackHandler()
    config = thread_config(ctx.user_id, thread_id, run_id=run_id, env=env, callbacks=[usage])
    started = time.perf_counter()
    for token, meta in agent.stream(graph_input, config, context=ctx, stream_mode="messages"):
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
            bubble = {"role": "assistant", "content": m.text}
            if m.response_metadata.get("semantic_cache") == "hit":
                bubble["cached"] = True
            out.append(bubble)
    return out


def pending_email(agent, user_id: str, thread_id: str) -> dict | None:
    """The send_email call waiting for the user's approval, as {"id", "subject", "body"}, or None.

    id is the interrupt id: unique per paused call, so the UI can key its widgets by it.
    """
    for item in agent.get_state(thread_config(user_id, thread_id)).interrupts:
        for action in item.value.get("action_requests", []):
            if action["name"] == "send_email":
                return {"id": item.id, **action["args"]}
    return None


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
