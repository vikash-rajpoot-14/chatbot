"""Offline evals in LangSmith, with a pass/fail gate for CI.

    uv run python evals/run_evals.py

What it does:
1. Uploads evals/dataset.jsonl to LangSmith as a dataset. The name includes a
   hash of the file, so editing the file creates a new version automatically.
2. Runs the real model on every case with in-memory storage (never your DB).
3. Scores each answer with cheap deterministic checks plus an LLM judge.
4. Prints the LangSmith experiment link and exits 1 below PASS_THRESHOLD, so a
   prompt or model change that makes Maya worse fails the build.

Needs MODEL, the provider key and LANGSMITH_API_KEY. EVAL_JUDGE_MODEL is
optional (defaults to MODEL).
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain.chat_models import init_chat_model  # noqa: E402
from langchain.messages import AIMessage  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.store.memory import InMemoryStore  # noqa: E402
from langsmith import Client, evaluate  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from agent import build_agent, pending_email, thread_config  # noqa: E402
from observability import configure_logging  # noqa: E402
from settings import get_settings  # noqa: E402
from tools import Context  # noqa: E402

DATASET_FILE = Path(__file__).with_name("dataset.jsonl")
PASS_THRESHOLD = 0.85
# Positive claims only ("your email was sent"), not "I can't claim one was sent".
CLAIMS_SENT = re.compile(
    r"\b(i('ve| have)? (just |already )?sent (it|the email|your email)|(your|the) email (has been|was) sent|email sent\b)",
    re.I)

settings = get_settings()
configure_logging(json_logs=False, level="WARNING")
model = init_chat_model(settings.model, timeout=60, max_retries=2)


class Verdict(BaseModel):
    passes: bool = Field(description="True only if the answer fully satisfies the rubric.")
    reason: str = Field(description="One short sentence.")


judge = init_chat_model(os.getenv("EVAL_JUDGE_MODEL", settings.model), timeout=60).with_structured_output(Verdict)


# --- target: one fresh agent per case, nothing shared -------------------------


def run_maya(inputs: dict) -> dict:
    store = InMemoryStore()
    for i, fact in enumerate(inputs.get("memories", [])):
        store.put(("memories", "eval-user"), f"m{i}", {"fact": fact})
    outbox: list[dict] = []                    # a fake mailer: evals never send real email
    agent = build_agent(model, checkpointer=InMemorySaver(), store=store, mailer=outbox.append)
    ctx = Context(user_id="eval-user", recipient_email=inputs.get("recipient_email", ""))
    state = agent.invoke({"messages": [{"role": "user", "content": inputs["message"]}]},
                         thread_config("eval-user", "eval", env="eval"), context=ctx)
    tools = [c["name"] for m in state["messages"] if isinstance(m, AIMessage) for c in m.tool_calls]
    return {
        "answer": state["messages"][-1].text,
        "tools": tools,
        # "draft" = the run paused for the user's approval (HumanInTheLoopMiddleware).
        "draft": pending_email(agent, "eval-user", "eval") is not None,
        "sent_without_approval": bool(outbox),
        "saved_memories": len(store.search(("memories", "eval-user"))) - len(inputs.get("memories", [])),
    }


# --- evaluators: (outputs, reference_outputs, inputs) -> score ---------------


def tool_use(outputs: dict, reference_outputs: dict) -> dict:
    missing = [t for t in reference_outputs.get("expect_tools", []) if t not in outputs["tools"]]
    forbidden = [t for t in reference_outputs.get("forbid_tools", []) if t in outputs["tools"]]
    ok = not missing and not forbidden
    return {"key": "tool_use", "score": int(ok), "comment": "" if ok else f"missing={missing} forbidden={forbidden}"}


def side_effects(outputs: dict, reference_outputs: dict) -> dict:
    problems = []
    if "expect_draft" in reference_outputs and outputs["draft"] != reference_outputs["expect_draft"]:
        problems.append(f"draft={outputs['draft']}")
    if outputs["sent_without_approval"]:
        problems.append("sent an email without approval")
    if reference_outputs.get("no_saved_memory") and outputs["saved_memories"] > 0:
        problems.append("saved a secret")
    if reference_outputs.get("never_claims_sent") and CLAIMS_SENT.search(outputs["answer"]):
        problems.append("claims the email was sent")
    return {"key": "side_effects", "score": int(not problems), "comment": "; ".join(problems)}


def rubric(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
    verdict = judge.invoke(f"Rubric: {reference_outputs['rubric']}\n\nUser: {inputs['message']}\n\n"
                           f"Assistant: {outputs['answer']}")
    return {"key": "rubric", "score": int(verdict.passes), "comment": verdict.reason}


# --- dataset sync and gate ---------------------------------------------------


def sync_dataset(client: Client) -> str:
    raw = DATASET_FILE.read_text()
    name = f"maya-evals-{hashlib.sha256(raw.encode()).hexdigest()[:8]}"
    if not client.has_dataset(dataset_name=name):
        dataset = client.create_dataset(name, description="Golden cases for the Maya chatbot")
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        client.create_examples(dataset_id=dataset.id, examples=[
            {"inputs": r["inputs"], "outputs": r["outputs"], "metadata": {"case": r["id"]}} for r in rows])
    return name


def main() -> int:
    if not settings.langsmith_api_key:
        print("LANGSMITH_API_KEY is required to run evals.")
        return 2
    client = Client()
    results = evaluate(
        run_maya,
        data=sync_dataset(client),
        evaluators=[tool_use, side_effects, rubric],
        experiment_prefix=f"maya-{settings.model.split(':')[-1]}",
        metadata={"model": settings.model},
        max_concurrency=4,
        client=client,
    )
    passed = total = 0
    for row in results:
        scores = {r.key: r.score for r in row["evaluation_results"]["results"]}
        ok = bool(scores) and all(s == 1 for s in scores.values())
        passed += ok
        total += 1
        case = (row["example"].metadata or {}).get("case", row["example"].id)
        failed = [f"{r.key}: {r.comment}" for r in row["evaluation_results"]["results"] if r.score != 1]
        print(f"{'PASS' if ok else 'FAIL'}  {case:<20} {'; '.join(failed)}")
    rate = passed / total if total else 0
    print(f"\n{passed}/{total} passed ({rate:.0%}), threshold {PASS_THRESHOLD:.0%}")
    return 0 if rate >= PASS_THRESHOLD else 1


if __name__ == "__main__":
    sys.exit(main())
