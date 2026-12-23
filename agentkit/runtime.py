"""
A small agent runtime written from scratch (no LangChain, no LangGraph, no SDK tool runner).

The whole agent is one loop:

    while not done:
        turn = llm.complete(system, messages, tool_schemas)   # model DECIDES
        if turn has no tool calls: return turn.text            # stop condition
        for each tool call:
            validate -> check policy -> execute                # runtime ACTS
            append a tool_result tied to the call's id         # environment FEEDBACK
        enforce budgets (steps, tokens, wall clock, repeats)

The model only *requests* actions. This runtime validates, authorizes, executes,
records, and decides when to stop. That split is the main idea to explain in an interview.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from .tools import ToolCall, ToolRegistry, ToolResult


# --------------------------------------------------------------------------- model interface

@dataclass
class ModelTurn:
    """One response from the model, in a provider-neutral shape."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"          # end_turn | tool_use | max_tokens | refusal
    input_tokens: int = 0
    output_tokens: int = 0
    raw_content: Any = None                # provider blocks, replayed unchanged next turn


class LLM(Protocol):
    def complete(self, system: str, messages: list[dict], tools: list[dict]) -> ModelTurn: ...


# --------------------------------------------------------------------------- policy hook

@dataclass
class PolicyDecision:
    allowed: bool
    reason: str = ""


# A policy sees the call and everything that has happened so far, and can veto it.
# Mandatory business rules belong here (or in the tool server), never only in the prompt.
Policy = Callable[[ToolCall, list[dict]], PolicyDecision]


def allow_all(call: ToolCall, history: list[dict]) -> PolicyDecision:
    return PolicyDecision(True)


# --------------------------------------------------------------------------- results and trace

@dataclass
class AgentResult:
    final_text: str
    stop_reason: str                       # completed | max_steps | token_budget | timeout | refusal | error
    steps: int
    input_tokens: int
    output_tokens: int
    trace: list[dict]
    run_id: str

    @property
    def tool_calls(self) -> list[dict]:
        return [e for e in self.trace if e["event"] == "tool_result"]


class Tracer:
    """Append-only execution log. One JSON object per event, so it can be replayed or graded."""

    def __init__(self, run_id: str, path: str | None = None):
        self.run_id = run_id
        self.events: list[dict] = []
        self.path = path

    def log(self, event: str, **data: Any) -> None:
        record = {"run_id": self.run_id, "t": round(time.time(), 3), "event": event, **data}
        self.events.append(record)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")


# --------------------------------------------------------------------------- the agent

@dataclass
class AgentConfig:
    max_steps: int = 10                    # model calls per run
    max_total_tokens: int = 200_000        # input + output, summed over the run
    timeout_s: float = 120.0               # wall clock for the whole run
    max_identical_calls: int = 2           # same tool + same args more than this = loop
    parallel_read_only: bool = True        # run independent read-only tools concurrently
    max_result_chars: int = 8_000          # big tool results are truncated before the model sees them


class Agent:
    def __init__(
        self,
        llm: LLM,
        tools: ToolRegistry,
        system: str = "You are a helpful agent. Use tools when they help.",
        config: AgentConfig | None = None,
        policy: Policy = allow_all,
        trace_path: str | None = None,
    ):
        self.llm = llm
        self.tools = tools
        self.system = system
        self.config = config or AgentConfig()
        self.policy = policy
        self.trace_path = trace_path

    # ---------------------------------------------------------------- main loop
    def run(self, user_input: str, messages: list[dict] | None = None) -> AgentResult:
        cfg = self.config
        run_id = uuid.uuid4().hex[:12]
        tracer = Tracer(run_id, self.trace_path)
        messages = list(messages or []) + [{"role": "user", "content": user_input}]
        tracer.log("user", content=user_input)

        start = time.monotonic()
        in_tok = out_tok = 0
        call_counts: dict[str, int] = {}
        executed: list[dict] = []          # what the policy can inspect

        for step in range(1, cfg.max_steps + 1):
            if time.monotonic() - start > cfg.timeout_s:
                return self._finish(tracer, "", "timeout", step - 1, in_tok, out_tok)

            turn = self.llm.complete(self.system, messages, self.tools.schemas())
            in_tok += turn.input_tokens
            out_tok += turn.output_tokens
            tracer.log("model", step=step, text=turn.text, stop_reason=turn.stop_reason,
                       tool_calls=[{"id": c.id, "name": c.name, "args": c.args} for c in turn.tool_calls],
                       input_tokens=turn.input_tokens, output_tokens=turn.output_tokens)

            messages.append(self._assistant_message(turn))

            if turn.stop_reason == "refusal":
                return self._finish(tracer, turn.text, "refusal", step, in_tok, out_tok)
            if not turn.tool_calls:                         # the model chose to answer
                return self._finish(tracer, turn.text, "completed", step, in_tok, out_tok)
            if in_tok + out_tok > cfg.max_total_tokens:
                return self._finish(tracer, turn.text, "token_budget", step, in_tok, out_tok)

            results = self._execute_calls(turn.tool_calls, call_counts, executed, tracer)
            # Every tool_use gets exactly one tool_result, in one user message, matched by id.
            messages.append({"role": "user", "content": [r.as_block(cfg.max_result_chars) for r in results]})

        return self._finish(tracer, "", "max_steps", cfg.max_steps, in_tok, out_tok)

    # ---------------------------------------------------------------- tool execution
    def _execute_calls(self, calls, call_counts, executed, tracer) -> list[ToolResult]:
        cfg = self.config
        results: dict[str, ToolResult] = {}
        runnable: list[ToolCall] = []

        for call in calls:
            key = f"{call.name}:{json.dumps(call.args, sort_keys=True)}"
            call_counts[key] = call_counts.get(key, 0) + 1
            if call_counts[key] > cfg.max_identical_calls:
                results[call.id] = ToolResult.fail(call, "repeated_call",
                    "You already made this exact call. Use the earlier result or try something different.")
                continue
            if not self.tools.has(call.name):
                results[call.id] = ToolResult.fail(call, "unknown_tool",
                    f"No tool named '{call.name}'. Available: {', '.join(self.tools.names())}")
                continue
            problems = self.tools.validate(call)
            if problems:
                results[call.id] = ToolResult.fail(call, "invalid_arguments", "; ".join(problems))
                continue
            decision = self.policy(call, executed)
            if not decision.allowed:
                results[call.id] = ToolResult.fail(call, "permission_denied", decision.reason)
                continue
            runnable.append(call)

        # Read-only tools are safe to run side by side. Anything that changes state runs alone, in order.
        parallel = [c for c in runnable if cfg.parallel_read_only and self.tools.get(c.name).read_only]
        sequential = [c for c in runnable if c not in parallel]
        if parallel:
            with cf.ThreadPoolExecutor(max_workers=min(8, len(parallel))) as pool:
                for call, res in zip(parallel, pool.map(self.tools.execute, parallel)):
                    results[call.id] = res
        for call in sequential:
            results[call.id] = self.tools.execute(call)

        ordered = [results[c.id] for c in calls]
        for r in ordered:
            executed.append({"name": r.name, "args": r.args, "ok": r.ok, "content": r.content,
                             "error_type": r.error_type})
            tracer.log("tool_result", tool_call_id=r.call_id, name=r.name, args=r.args, ok=r.ok,
                       error_type=r.error_type, content=r.content, duration_ms=r.duration_ms)
        return ordered

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _assistant_message(turn: ModelTurn) -> dict:
        if turn.raw_content is not None:                    # replay provider blocks unchanged
            return {"role": "assistant", "content": turn.raw_content}
        blocks: list[dict] = []
        if turn.text:
            blocks.append({"type": "text", "text": turn.text})
        for c in turn.tool_calls:
            blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.args})
        return {"role": "assistant", "content": blocks}

    @staticmethod
    def _finish(tracer, text, reason, steps, in_tok, out_tok) -> AgentResult:
        tracer.log("finish", stop_reason=reason, final_text=text, steps=steps,
                   input_tokens=in_tok, output_tokens=out_tok)
        return AgentResult(text, reason, steps, in_tok, out_tok, tracer.events, tracer.run_id)
