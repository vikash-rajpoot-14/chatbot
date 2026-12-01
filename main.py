"""Maya: the Streamlit front end.

Run locally:   uv run streamlit run main.py
Deploy:        Streamlit Community Cloud (see README.md)

Who the user is:
- With an [auth] section in .streamlit/secrets.toml, users sign in with Google
  (st.login) and their email is their id. Production requires this.
- Without it, in dev only, the sidebar asks for a name.
"""

import re
import smtplib
import uuid

import streamlit as st
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import ValidationError

from agent import (
    build_agent,
    clear_pending_email,
    list_threads,
    load_state,
    new_id,
    save_thread_title,
    stream_reply,
    take_quota,
    visible_history,
)
import costs
from db import connect_db
from observability import configure_logging, log, record_feedback
from settings import Settings, get_settings
from tools import Context, send_email

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

st.set_page_config(page_title="Maya Assistant", page_icon="💬")


# ---------------------------------------------------------------------------
# Startup: settings, logging, backend and agent are built once per process
# ---------------------------------------------------------------------------

try:
    settings: Settings = get_settings()
except ValidationError as error:
    st.error(f"Configuration error. Fix your environment or Streamlit secrets.\n\n{error}")
    st.stop()


@st.cache_resource
def _logging() -> None:
    configure_logging(json_logs=settings.is_prod)


@st.cache_resource(show_spinner="Connecting to the database...")
def get_backend():
    if settings.db_uri:
        return connect_db(settings)
    log.warning("db.in_memory", reason="DB_URI not set; chats are lost on restart (dev only)")
    return InMemoryStore(), InMemorySaver()


@st.cache_resource
def get_agent():
    store, checkpointer = get_backend()
    model = init_chat_model(settings.model, timeout=settings.model_timeout_s, max_retries=settings.model_max_retries)
    fallback = None
    if settings.fallback_model:
        fallback = init_chat_model(settings.fallback_model, timeout=settings.model_timeout_s)
    return build_agent(model, checkpointer=checkpointer, store=store,
                       email_enabled=settings.email_enabled, fallback_model=fallback)


_logging()


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def _auth_configured() -> bool:
    try:
        return "auth" in st.secrets
    except Exception:            # no secrets.toml at all
        return False


def current_user() -> str:
    if _auth_configured():
        if not st.user.is_logged_in:
            st.title("Maya Assistant")
            st.write("Sign in to start chatting.")
            st.button("Sign in with Google", type="primary", on_click=st.login)
            st.stop()
        email = (st.user.email or "").lower()
        if settings.allowed and email not in settings.allowed:
            st.error(f"{email} does not have access to this app.")
            st.button("Sign out", on_click=st.logout)
            st.stop()
        return email
    if settings.is_prod:
        st.error("APP_ENV=prod needs Google sign-in: add an [auth] section to the app's secrets.")
        st.stop()
    name = st.sidebar.text_input("Your name (dev mode)").strip().lower()
    if not name:
        st.title("Maya Assistant")
        st.info("Dev mode: enter your name in the sidebar. Production uses Google sign-in.")
        st.stop()
    return name


user_id = current_user()
agent = get_agent()
store, _ = get_backend()

if st.session_state.get("user_id") != user_id:            # new sign-in: start fresh
    st.session_state.user_id = user_id
    st.session_state.thread_id = new_id()
    st.session_state.feedback_runs = {}
    st.session_state.turn_costs = {}          # (thread, answer) -> Usage, for the caption under each answer

# ---------------------------------------------------------------------------
# Sidebar: conversations, email recipient, account
# ---------------------------------------------------------------------------

sb = st.sidebar
sb.header("Maya")
if sb.button("New chat", width="stretch"):
    st.session_state.thread_id = new_id()
    st.rerun()

for thread_id, title in list_threads(store, user_id):
    current = thread_id == st.session_state.thread_id
    if sb.button(("▸ " if current else "") + title, key=f"thread-{thread_id}", width="stretch"):
        st.session_state.thread_id = thread_id
        st.rerun()

can_email = settings.email_enabled and (not settings.allowed or user_id in settings.allowed)
recipient = ""
if can_email:
    sb.divider()
    recipient = sb.text_input("Email recipient", help="Maya drafts to this address. Nothing is sent until you click Send.")
    recipient = recipient.strip()
    if recipient and not EMAIL_RE.match(recipient):
        sb.error("That does not look like an email address.")
        recipient = ""

def _money(u: costs.Usage) -> str:
    return f"${u.usd:.4f} · {u.tokens:,} tokens"


sb.divider()
sb.subheader("Usage")
sb.caption(f"This chat: {_money(costs.chat_cost(store, user_id, st.session_state.thread_id))}")
sb.caption(f"All your chats: {_money(costs.user_cost(store, user_id))}")

if not settings.is_prod or user_id in settings.admins:
    with sb.expander("App-wide cost (admin)"):
        everyone, today = costs.global_cost(store), costs.today_cost(store)
        st.metric("All time", f"${everyone.usd:.4f}", help=f"{everyone.turns:,} turns, {everyone.tokens:,} tokens")
        cap = f" of ${settings.max_daily_cost_usd:.2f} cap" if settings.max_daily_cost_usd else ""
        st.metric("Today", f"${today.usd:.4f}", help=f"{today.turns:,} turns{cap}")
        if rows := costs.top_users(store):
            st.dataframe([{"user": u, "usd": round(c.usd, 4), "turns": c.turns, "tokens": c.tokens} for u, c in rows],
                         hide_index=True, width="stretch")

if _auth_configured():
    sb.divider()
    sb.caption(f"Signed in as {user_id}")
    sb.button("Sign out", on_click=st.logout)

# ---------------------------------------------------------------------------
# Conversation
# ---------------------------------------------------------------------------

thread_id = st.session_state.thread_id
ctx = Context(user_id=user_id, recipient_email=recipient)
tracing = settings.langsmith_tracing and settings.langsmith_api_key is not None


def _on_feedback(run_id: str) -> None:
    value = st.session_state.get(f"fb-{run_id}")
    if value is not None:
        record_feedback(run_id, score=int(value), enabled=tracing)


st.header("Maya Assistant")
state = load_state(agent, user_id, thread_id)
for message in visible_history(state):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if turn := st.session_state.turn_costs.get((thread_id, message["content"])):
            st.caption(f"{_money(turn)}")
        run_id = st.session_state.feedback_runs.get((thread_id, message["content"]))
        if run_id and tracing:
            st.feedback("thumbs", key=f"fb-{run_id}", on_change=_on_feedback, args=(run_id,))

if pending := state.get("pending_email"):
    with st.container(border=True):
        st.subheader("Review email before sending")
        st.write(f"**To:** {pending['to']}")
        st.write(f"**Subject:** {pending['subject']}")
        st.text(pending["body"])
        send_col, discard_col = st.columns(2)
        if send_col.button("Send this email", type="primary", disabled=not can_email):
            try:
                send_email(pending, settings.gmail_address, settings.gmail_app_password.get_secret_value())
            except (OSError, RuntimeError, smtplib.SMTPException) as error:
                log.error("email.failed", user_id=user_id, error=str(error))
                st.error(f"Email was not sent: {error}")
            else:
                log.info("email.sent", user_id=user_id, thread_id=thread_id)
                clear_pending_email(agent, user_id, thread_id)
                st.toast("Email sent.")
                st.rerun()
        if discard_col.button("Discard draft"):
            clear_pending_email(agent, user_id, thread_id)
            st.rerun()

if prompt := st.chat_input("Ask Maya anything", max_chars=settings.max_message_chars):
    with st.chat_message("user"):
        st.markdown(prompt)
    if not take_quota(store, user_id, settings.max_messages_per_day):
        st.warning(f"You reached today's limit of {settings.max_messages_per_day} messages. Come back tomorrow.")
        st.stop()
    if settings.max_daily_cost_usd and costs.today_cost(store).usd >= settings.max_daily_cost_usd:
        log.warning("cost.daily_cap_reached", cap=settings.max_daily_cost_usd)
        st.warning("Maya has reached today's spending limit. Please try again tomorrow.")
        st.stop()
    run_id = str(uuid.uuid4())                 # = the LangSmith trace id, so feedback lands on this turn
    with st.chat_message("assistant"):
        try:
            turn_result: dict = {}
            st.write_stream(stream_reply(agent, prompt, ctx, thread_id, run_id, env=settings.app_env,
                                         result=turn_result))
        except Exception:
            log.exception("chat.failed", user_id=user_id, thread_id=thread_id, run_id=run_id)
            st.error("Sorry, something went wrong on my side. Please try again in a moment.")
            st.stop()
    save_thread_title(store, user_id, thread_id, prompt)
    turn_usage = turn_result.get("usage")
    if turn_usage is not None:
        costs.record(store, user_id, thread_id, turn_usage)
    # Key feedback on the saved final answer (the stream may also include text written before a tool call).
    bubbles = visible_history(load_state(agent, user_id, thread_id))
    if bubbles and bubbles[-1]["role"] == "assistant":
        st.session_state.feedback_runs[(thread_id, bubbles[-1]["content"])] = run_id
        if turn_usage is not None:
            st.session_state.turn_costs[(thread_id, bubbles[-1]["content"])] = turn_usage
    st.rerun()                                 # redraw from saved state: feedback widget, email draft
