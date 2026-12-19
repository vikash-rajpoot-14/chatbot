import pytest
from langgraph.store.memory import InMemoryStore

from agent import (
    list_threads,
    load_state,
    pending_email,
    resume_email,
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


EMAIL = {"subject": "Late", "body": "Running late."}


def _ask_for_email(agent, run: str) -> None:
    "".join(stream_reply(agent, "email my boss", CTX, "t1", run_id=f"00000000-0000-0000-0000-00000000000{run}"))


def test_send_email_pauses_for_approval_before_smtp(make_agent, outbox):
    agent, _, _ = make_agent(ai(send_email=EMAIL), ai("Sent!"))
    _ask_for_email(agent, "5")
    assert outbox == []                                          # nothing sent yet
    draft = pending_email(agent, "vikash", "t1")
    assert draft is not None and {k: draft[k] for k in EMAIL} == EMAIL
    text = "".join(resume_email(agent, {"type": "approve"}, CTX, "t1", run_id="00000000-0000-0000-0000-00000000000a"))
    assert text == "Sent!"
    assert outbox == [{"to": "boss@example.com", **EMAIL}]
    assert pending_email(agent, "vikash", "t1") is None


def test_user_can_edit_email_before_sending(make_agent, outbox):
    agent, model, _ = make_agent(ai(send_email=EMAIL), ai("Sent your edited email."))
    _ask_for_email(agent, "6")
    edited = {"subject": "Late today", "body": "Running 30 minutes late."}
    "".join(resume_email(agent, {"type": "edit", "edited_action": {"name": "send_email", "args": edited}},
                         CTX, "t1", run_id="00000000-0000-0000-0000-00000000000b"))
    assert outbox == [{"to": "boss@example.com", **edited}]
    assert "Email sent" in model.calls[-1][-1].text


def test_cancelled_email_is_never_sent(make_agent, outbox):
    agent, model, _ = make_agent(ai(send_email=EMAIL), ai("Okay, I won't send it."))
    _ask_for_email(agent, "7")
    "".join(resume_email(agent, {"type": "reject", "message": "The user cancelled this email."},
                         CTX, "t1", run_id="00000000-0000-0000-0000-00000000000c"))
    assert outbox == []
    assert "cancelled" in model.calls[-1][-1].text
    assert pending_email(agent, "vikash", "t1") is None


def test_send_email_without_recipient_skips_review_and_sends_nothing(make_agent, outbox):
    agent, model, _ = make_agent(ai(send_email={"subject": "x", "body": "y"}), ai("Please add a recipient."))
    ctx = Context(user_id="vikash")
    "".join(stream_reply(agent, "email someone", ctx, "t1", run_id="00000000-0000-0000-0000-000000000008"))
    assert pending_email(agent, "vikash", "t1") is None
    assert outbox == []
    assert "enter one in the sidebar" in model.calls[-1][-1].text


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


# --- semantic cache --------------------------------------------------------------


def _ask(agent, message, thread, cache, user="vikash", n=0):
    out: dict = {}
    ctx = Context(user_id=user, recipient_email="boss@example.com")
    text = "".join(stream_reply(agent, message, ctx, thread, run_id=f"00000000-0000-0000-0000-0000000001{n:02d}",
                                result=out, cache=cache))
    return text, out


def test_repeated_first_question_is_answered_from_cache(make_agent):
    from tests.conftest import FakeAnswerCache
    cache = FakeAnswerCache()
    agent, model, _ = make_agent(ai("I can chat, remember things and send emails."), ai("Sure, tell me more."))
    text, out = _ask(agent, "what can you do?", "t1", cache, n=1)
    assert out["cache_hit"] is False and cache.entries
    text, out = _ask(agent, "what can you do?", "t2", cache, n=2)
    assert (text, out["cache_hit"], out["usage"].usd) == ("I can chat, remember things and send emails.", True, 0)
    assert len(model.calls) == 1                                      # the model was not called again
    assert visible_history(load_state(agent, "vikash", "t2"))[-1]["cached"] is True
    _ask(agent, "great, and then?", "t2", cache, n=3)                 # the cached chat continues normally
    assert len(visible_history(load_state(agent, "vikash", "t2"))) == 4


def test_cache_is_per_user_and_first_turn_only(make_agent):
    from tests.conftest import FakeAnswerCache
    cache = FakeAnswerCache()
    agent, _, _ = make_agent(ai("Hello!"), ai("Follow-up answer."), ai("Hi stranger."))
    _ask(agent, "hi", "t1", cache, n=4)
    _ask(agent, "hi", "t1", cache, n=5)                               # second turn: model, not cache
    assert list(cache.entries) == [("vikash", "hi")]
    _, out = _ask(agent, "hi", "t9", cache, user="someone-else", n=6)
    assert out["cache_hit"] is False                                  # never another user's answer


def test_tool_turns_are_not_cached_and_remember_clears_user_cache(make_agent):
    from tests.conftest import FakeAnswerCache
    cache = FakeAnswerCache()
    cache.save("vikash", "dinner idea?", "Try a chicken curry.")
    agent, _, _ = make_agent(ai(remember={"fact": "is vegetarian"}), ai("Noted."))
    _ask(agent, "I'm vegetarian", "t1", cache, n=7)
    assert cache.entries == {}                                         # stale answer dropped, tool turn not saved


def test_private_questions_are_not_cached(make_agent):
    from tests.conftest import FakeAnswerCache
    cache = FakeAnswerCache()
    agent, _, _ = make_agent(ai("Okay."))
    _ask(agent, "my card number is 4111 1111 1111 1111", "t1", cache, n=8)
    assert cache.entries == {}


def test_broken_cache_does_not_break_chat(make_agent):
    class DownCache:
        def lookup(self, *a): raise ConnectionError("redis down")
        def save(self, *a): raise ConnectionError("redis down")
        def forget_user(self, *a): raise ConnectionError("redis down")
    agent, _, _ = make_agent(ai("Still here."))
    text, out = _ask(agent, "hello", "t1", DownCache(), n=9)
    assert (text, out["cache_hit"]) == ("Still here.", False)
