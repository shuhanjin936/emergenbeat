"""
Model adapters. The runtime only depends on `complete(system, messages, tools) -> ModelTurn`,
so the loop can be tested with a scripted fake model and run for real with Claude.
"""

from __future__ import annotations

import os
from typing import Callable

from .runtime import ModelTurn
from .tools import ToolCall


class ScriptedLLM:
    """A fake model for unit tests and offline demos: returns pre-written turns in order.

    Each script item is either a ModelTurn or a function(messages) -> ModelTurn, so a
    scripted step can react to the previous tool result (e.g. stop if verification failed).
    """

    def __init__(self, script: list[ModelTurn | Callable[[list[dict]], ModelTurn]]):
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        self.calls.append([dict(m) for m in messages])
        if not self.script:
            return ModelTurn(text="(script finished)", stop_reason="end_turn")
        item = self.script.pop(0)
        turn = item(messages) if callable(item) else item
        turn.input_tokens = turn.input_tokens or sum(len(str(m["content"])) // 4 for m in messages)
        turn.output_tokens = turn.output_tokens or max(1, len(turn.text) // 4)
        return turn


def call(name: str, args: dict, call_id: str | None = None) -> ToolCall:
    """Shorthand for scripts: call("get_reviews", {"movie_id": 1726})."""
    return ToolCall(call_id or f"toolu_{name}_{abs(hash(str(args))) % 10**6}", name, args)


def last_tool_results(messages: list[dict]) -> list[dict]:
    """The tool_result blocks from the most recent user message (handy inside scripted steps)."""
    for m in reversed(messages):
        if m["role"] == "user" and isinstance(m["content"], list):
            return [b for b in m["content"] if b.get("type") == "tool_result"]
    return []


class ClaudeLLM:
    """Claude via the Anthropic Messages API, with the loop left to our own runtime.

    Credentials: run `ant auth login` once, or set ANTHROPIC_API_KEY.
    """

    def __init__(self, model: str | None = None, max_tokens: int = 16000, effort: str = "medium"):
        import anthropic  # imported here so tests never need the package or a key

        self.client = anthropic.Anthropic()
        self.model = model or os.getenv("AGENT_MODEL", "claude-opus-5-5")
        self.max_tokens = max_tokens
        self.effort = effort

    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn:
        # Server-side fallbacks: if a safety classifier declines, the API retries on a substitute model.
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            tools=tools,
            output_config={"effort": self.effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in response.content if b.type == "tool_use"]
        return ModelTurn(
            text=text,
            tool_calls=calls,
            stop_reason=response.stop_reason or "end_turn",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            # Replay the assistant blocks exactly as returned (thinking blocks included) on the next request.
            raw_content=[b.model_dump(exclude_none=True) for b in response.content],
        )
