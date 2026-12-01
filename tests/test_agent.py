import pytest
from langgraph.store.memory import InMemoryStore

from agent import (
    clear_pending_email,
    list_threads,
    load_state,
    save_thread_title,
    stream_reply,
    take_quota,
    visible_history,
)
from settings import Settings
from tests.conftest import ai
from tools import Context

CTX = Context(user_id="vikash", recipient_email="boss@example.com")


def test_streams_answer_and_keeps_history(make_agent):
    agent, _, _ = make_agent(ai("Hello Vikash!"))
    text = "".join(stream_reply(agent, "hi", CTX, "t1", run_id="00000000-0000-0000-0000-000000000001"))
    assert text == "Hello Vikash!"
    assert visible_history(load_state(agent, "vikash", "t1")) == [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "Hello Vikash!"}]


def test_remember_saves_fact_under_this_user_only(make_agent):
    agent, _, store = make_agent(ai(remember={"fact": "is vegetarian"}), ai("Noted."))
    "".join(stream_reply(agent, "I'm vegetarian", CTX, "t1", run_id="00000000-0000-0000-0000-000000000002"))
    assert [i.value["fact"] for i in store.search(("memories", "vikash"))] == ["is vegetarian"]
    assert store.search(("memories", "someone-else")) == []


def test_remember_refuses_secrets(make_agent):
    agent, model, store = make_agent(ai(remember={"fact": "my password is hunter2"}), ai("I won't store that."))
    "".join(stream_reply(agent, "remember my password", CTX, "t1", run_id="00000000-0000-0000-0000-000000000003"))
    assert store.search(("memories", "vikash")) == []
    assert "never stored" in model.calls[-1][-1].text


def test_memories_are_in_the_system_prompt(make_agent):
    agent, model, store = make_agent(ai("Try a paneer curry."))
    store.put(("memories", "vikash"), "m1", {"fact": "is vegetarian"})
    "".join(stream_reply(agent, "dinner idea?", CTX, "t1", run_id="00000000-0000-0000-0000-000000000004"))
    assert "is vegetarian" in model.calls[0][0].text


def test_draft_email_goes_to_state_not_smtp(make_agent):
    agent, _, _ = make_agent(ai(draft_email={"subject": "Late", "body": "Running late."}), ai("Draft ready."))
    "".join(stream_reply(agent, "email my boss", CTX, "t1", run_id="00000000-0000-0000-0000-000000000005"))
    state = load_state(agent, "vikash", "t1")
    assert state["pending_email"] == {"to": "boss@example.com", "subject": "Late", "body": "Running late."}
    clear_pending_email(agent, "vikash", "t1")
    assert load_state(agent, "vikash", "t1").get("pending_email") is None


def test_draft_email_without_recipient_creates_nothing(make_agent):
    agent, model, _ = make_agent(ai(draft_email={"subject": "x", "body": "y"}), ai("Please add a recipient."))
    ctx = Context(user_id="vikash")
    "".join(stream_reply(agent, "email someone", ctx, "t1", run_id="00000000-0000-0000-0000-000000000006"))
    assert not load_state(agent, "vikash", "t1").get("pending_email")
    assert "enter a recipient" in model.calls[-1][-1].text


def test_threads_are_scoped_per_user(make_agent):
    agent, _, _ = make_agent(ai("one"))
    "".join(stream_reply(agent, "hi", CTX, "t1", run_id="00000000-0000-0000-0000-000000000007"))
    assert visible_history(load_state(agent, "intruder", "t1")) == []


def test_quota_and_thread_list():
    store = InMemoryStore()
    assert [take_quota(store, "u", 2) for _ in range(3)] == [True, True, False]
    save_thread_title(store, "u", "a", "Plan my trip to Goa next week please")
    save_thread_title(store, "u", "a", "second message does not rename")
    assert list_threads(store, "u") == [("a", "Plan my trip to Goa next week please"[:40])]


def test_prod_refuses_unsafe_config(monkeypatch):
    for key in ("DB_URI", "LANGSMITH_TRACING", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="refusing to start"):
        Settings(_env_file=None, APP_ENV="prod", MODEL="openai:x", OPENAI_API_KEY="k")


def test_turn_usage_prices_tokens_and_cached_input():
    import costs
    turn = costs.turn_usage({"gpt-5.4-mini-2026-03-17": {
        "input_tokens": 1_000_000, "output_tokens": 1_000_000, "input_token_details": {"cache_read": 400_000}}})
    # 600k fresh input x $0.75 + 400k cached x $0.075 + 1M output x $4.50
    assert round(turn.usd, 4) == round(0.45 + 0.03 + 4.50, 4)
    assert (turn.turns, turn.tokens) == (1, 2_000_000)
    assert costs.turn_usage({"mystery-model": {"input_tokens": 10, "output_tokens": 5}}).usd == 0


def test_costs_roll_up_per_chat_user_and_app():
    import costs
    store = InMemoryStore()
    turn = costs.Usage(input_tokens=100, output_tokens=50, usd=0.01, turns=1)
    costs.record(store, "a", "t1", turn)
    costs.record(store, "a", "t2", turn)
    costs.record(store, "b", "t1", turn)
    assert costs.chat_cost(store, "a", "t1").turns == 1
    assert round(costs.user_cost(store, "a").usd, 4) == 0.02
    assert costs.global_cost(store).turns == 3
    assert costs.today_cost(store).tokens == 450
    assert [u for u, _ in costs.top_users(store)] == ["a", "b"]


def test_stream_reply_reports_usage(make_agent):
    agent, _, _ = make_agent(ai("hi"))
    out: dict = {}
    "".join(stream_reply(agent, "hi", CTX, "t9", run_id="00000000-0000-0000-0000-000000000009", result=out))
    assert out["usage"].turns == 1
