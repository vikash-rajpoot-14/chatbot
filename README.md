# Maya: a production-ready chatbot

A Streamlit chat assistant with long-term memory, human-approved email, a Redis semantic answer cache,
Google sign-in, LangSmith tracing, user feedback and evals. It deploys for
free on Streamlit Community Cloud with a free Postgres (Neon or Supabase)
and the free LangSmith Developer plan.

```
.
├── main.py            Streamlit UI: sign-in, chat list, streaming, feedback, email review, daily limit
├── agent.py           build_agent() factory + per-turn helpers (no Streamlit, so it is testable)
├── tools.py           remember, send_email (paused for approval by HumanInTheLoopMiddleware), smtp_send
├── db.py              Postgres checkpointer + vector store, pool tuned for serverless Postgres
├── semantic_cache.py  Redis semantic answer cache (redisvl): per user, per day, first turn only
├── settings.py        validated config; APP_ENV=prod refuses unsafe settings
├── observability.py   structlog logs, LangSmith feedback
├── costs.py           priced token usage per turn, chat, user and app; daily spend cap
├── tests/             unit tests with a scripted model (no API calls, under a second)
├── evals/             golden dataset + LangSmith experiment with a pass/fail gate
├── requirements.txt   what Streamlit Cloud installs
├── Dockerfile         optional, for container hosts
└── .streamlit/        config.toml, secrets.toml.example
```

## What makes it production-ready

| Concern | How |
|---|---|
| Identity | Google sign-in with `st.login`; the email is the user id. Optional `ALLOWED_EMAILS` allowlist |
| Data isolation | Memories, chats and quotas are keyed by user; thread ids are prefixed with the user id |
| Persistence | Chats (checkpointer) and memories (pgvector store) in Postgres; chat list in the sidebar |
| Cost tracking | Each answer shows its cost; sidebar shows this chat and your total; admins see app total, today vs cap, top users |
| Semantic cache | A repeated first question, even reworded, is answered from Redis with no model call. Scoped per user and per day, skips tool turns and private-looking questions, cleared when a memory is saved, and bypassed if Redis is down |
| Cost control | Daily spend cap for the app (`MAX_DAILY_COST_USD`), daily message limit per user, model and tool call caps per turn, summarization of long chats |
| Safe side effects | `HumanInTheLoopMiddleware` pauses every `send_email` call until the user approves, edits or cancels it; the recipient comes from the UI |
| Privacy | Email addresses and card numbers are redacted before the model; secrets are never saved as memories |
| Resilience | Model timeout and retries, optional fallback model, friendly error instead of a stack trace |
| Observability | One LangSmith trace per turn with user, thread and env metadata; thumbs feedback on that trace; JSON logs with latency and tokens |
| Quality | Unit tests on every push; LangSmith evals with deterministic checks + LLM judge gate on main |
| Config | Validated once at startup; `APP_ENV=prod` refuses to start without a database or tracing |

## Run locally

```bash
cp .env.example .env                  # fill in OPENAI_API_KEY (DB_URI optional)
uv sync
uv run streamlit run main.py          # http://localhost:8501
uv run pytest -q                      # unit tests
uv run python evals/run_evals.py      # evals (needs LANGSMITH_API_KEY)
```

Or with Docker (app + Postgres with pgvector + Redis):

```bash
docker compose up --build             # http://localhost:8501
```

Without an `[auth]` section in `.streamlit/secrets.toml` the app runs in dev
mode and asks for a name. Without `DB_URI` chats are kept in memory. Without
`REDIS_URL` the semantic cache is off.

## Deploy for free

All four services below have a free tier that is enough for a personal or
demo chatbot. You only pay OpenAI for tokens.

1. **Database: Neon** (neon.tech, free). Create a project, run
   `CREATE EXTENSION IF NOT EXISTS vector;` in its SQL editor, and copy the
   *pooled* connection string. The app creates its tables on first start.
   Supabase works the same way.
2. **LangSmith** (smith.langchain.com, free Developer plan). Create an API key.
3. **Google sign-in** (console.cloud.google.com, free). APIs & Services →
   OAuth consent screen (External), then Credentials → OAuth client ID →
   Web application. Add `https://YOUR-APP.streamlit.app/oauth2callback` as an
   authorized redirect URI. Add `http://localhost:8501/oauth2callback` too if
   you want to test sign-in locally.
4. **Push the repo to GitHub.** `.env` and `secrets.toml` are git-ignored.
   Check with `git status` that neither is staged.
5. **Streamlit Community Cloud** (share.streamlit.io, free). Create app → pick
   the repo, branch `main`, main file `main.py`. Under Advanced
   settings choose Python 3.13 and paste your filled-in
   `.streamlit/secrets.toml.example` into Secrets. Deploy.
6. **CI** (optional). In GitHub → Settings → Secrets and variables → Actions, add
   `OPENAI_API_KEY` and `LANGSMITH_API_KEY`. `.github/workflows/ci.yml`
   then runs tests and a Docker build on every push. Set the repository variable
   `RUN_EVALS=true` to also run evals on `main`.

Free-tier limits worth knowing: Streamlit apps sleep after a period without
visitors and wake on the next visit. Neon suspends idle databases, which the
connection pool handles. LangSmith's free plan includes a monthly trace quota.

## Observability in LangSmith

- **Traces**: project `maya-chatbot`. Each turn is a `maya-chat` run. Filter by
  `metadata.user_id`, `metadata.thread_id` or the `env:prod` tag.
- **Feedback**: the thumbs under each answer appear as the `user_thumbs` score.
  Filter `user_thumbs = 0` to find bad answers.
- **Monitoring**: the project's Monitor tab charts latency, errors, tokens and
  feedback over time. Add an alert on error rate or latency there.
- **Online evals** (optional): Project → Rules → add an LLM-as-judge rule on a
  sample of production traces, for example "did the assistant claim an email
  was sent?".
- **Closing the loop**: add a bad trace to a dataset from the trace view, copy
  the case into `evals/dataset.jsonl`, and the next eval run guards against it.

## Evals

`evals/dataset.jsonl` holds the golden cases: greeting, saving and using
memories, refusing to store a password, drafting an email, a missing recipient,
a prompt injection and an unknown fact. `run_evals.py` uploads the file as a
LangSmith dataset, runs the real model on each case with in-memory storage, and
scores it three ways:

- `tool_use`: the expected tools were called and forbidden ones were not.
- `side_effects`: paused for approval or not, nothing sent without approval, no secret saved, never claims "sent".
- `rubric`: an LLM judge checks the answer against the case's rubric.

It exits with status 1 when fewer than 85% of cases pass. Compare experiments
side by side in LangSmith after a prompt or model change.

## Semantic cache

Set `REDIS_URL` to a Redis with the query engine: Redis 8 (`docker run -d -p 6379:6379 redis:8`),
Redis Stack, or Redis Cloud's free tier. Ask a question in a new chat, then ask it again
(or reworded) in another new chat: the second answer comes from Redis, costs $0 and is
marked "Answered from the semantic cache".

How a hit is decided: the question is normalised (case, spacing, end punctuation),
embedded with `text-embedding-3-small`, and matched by cosine distance against
that user's entries from today. The default threshold is 0.15. Measured distances
from "What can you help me with?": "What things can you help me with?" 0.109 (hit),
"How can you help me?" 0.201 (miss), "Can you help me write an email?" 0.461 (miss).
A wrong cached answer costs more than a miss, so tune `SEMANTIC_CACHE_DISTANCE`
against your own traffic before loosening it.

What is never cached, and why: follow-up turns (they depend on the conversation),
turns that called a tool (the side effect would be skipped), and questions with an
email address, a long number or a secret-like word (the cache would store them in
clear text). A saved memory drops the user's entries, since it can change answers.

`REDIS_URL=redis://localhost:6379 uv run pytest tests/test_semantic_cache.py` runs the
Redis tests; CI runs them against a Redis service container.

## Email

Set `GMAIL_ADDRESS` and `GMAIL_APP_PASSWORD`; the password must be a Google
**App Password** (16 characters, created after enabling 2-Step Verification),
not your normal Gmail password. Enter the recipient in the sidebar and ask Maya
for an email. Maya calls `send_email`, and `HumanInTheLoopMiddleware` pauses the
run before the tool executes. The app shows the email; you can edit the subject
and body, then click **Send email** (an `approve` or `edit` decision) or
**Cancel** (a `reject` decision). The run resumes with your decision and Maya
replies. Chat input is disabled while an email waits for approval. When
`ALLOWED_EMAILS` is set, only those users can send.
