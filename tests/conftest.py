"""Unit-test doubles. Tests never call a real model, database or SMTP server."""

import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # the app uses flat imports

from agent import build_agent  # noqa: E402


class ScriptedChatModel(BaseChatModel):
    """Replies with the scripted AIMessages in order."""

    script: list[AIMessage]
    calls: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        if not self.script:
            raise AssertionError("ScriptedChatModel ran out of replies")
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def ai(text: str = "", **tool_calls: Any) -> AIMessage:
    """ai("hi") or ai(remember={"fact": "likes tea"})."""
    calls = [{"name": n, "args": a, "id": f"call-{n}-{i}"} for i, (n, a) in enumerate(tool_calls.items())]
    return AIMessage(content=text, tool_calls=calls)


@pytest.fixture
def make_agent():
    def _make(*script: AIMessage):
        model = ScriptedChatModel(script=list(script), calls=[])
        store = InMemoryStore()
        return build_agent(model, checkpointer=InMemorySaver(), store=store), model, store
    return _make
