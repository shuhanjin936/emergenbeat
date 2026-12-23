"""
Tool registry: the runtime's list of actions the model may request.

A tool = name + description + JSON Schema for its inputs + a Python function.
The model never sees the function, only the schema and description.
"""

from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

_JSON_TYPES = {
    "string": str, "integer": int, "number": (int, float), "boolean": bool,
    "array": list, "object": dict, "null": type(None),
}


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: dict
    fn: Callable[..., Any]
    read_only: bool = True          # read-only tools may run in parallel and be retried safely


@dataclass
class ToolResult:
    call_id: str
    name: str
    args: dict
    ok: bool
    content: Any
    error_type: str | None = None   # unknown_tool | invalid_arguments | permission_denied | repeated_call | tool_error
    duration_ms: float = 0.0

    @classmethod
    def fail(cls, call: ToolCall, error_type: str, message: str) -> "ToolResult":
        return cls(call.id, call.name, call.args, False, {"error": error_type, "message": message}, error_type)

    def as_block(self, max_chars: int = 8000) -> dict:
        """The message block the model sees. Errors go back to the model instead of crashing the run."""
        text = self.content if isinstance(self.content, str) else json.dumps(self.content, default=str)
        if len(text) > max_chars:
            text = text[:max_chars] + f"... [truncated {len(text) - max_chars} chars; ask for fewer rows or the next page]"
        block = {"type": "tool_result", "tool_use_id": self.call_id, "content": text}
        if not self.ok:
            block["is_error"] = True
        return block


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    # ---------------------------------------------------------------- registration
    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec

    def tool(self, description: str, input_schema: dict, read_only: bool = True, name: str | None = None):
        """Decorator form: @registry.tool("...", {...schema...})"""
        def wrap(fn):
            self.register(ToolSpec(name or fn.__name__, description, input_schema, fn, read_only))
            return fn
        return wrap

    def has(self, name: str) -> bool:
        return name in self._tools

    def get(self, name: str) -> ToolSpec:
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict]:
        """What the model receives. Sorted so the prompt prefix is stable (good for prompt caching)."""
        return [{"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in sorted(self._tools.values(), key=lambda t: t.name)]

    # ---------------------------------------------------------------- validation
    def validate(self, call: ToolCall) -> list[str]:
        """Check the model's arguments against the schema. Valid JSON is not the same as a sensible call,
        so tools still check meaning (e.g. that a movie_id exists) and return a clear error if not."""
        schema = self._tools[call.name].input_schema
        if not isinstance(call.args, dict):
            return ["arguments must be a JSON object"]
        problems = []
        props = schema.get("properties", {})
        for req in schema.get("required", []):
            if req not in call.args:
                problems.append(f"missing required argument '{req}'")
        for key, value in call.args.items():
            if key not in props:
                if schema.get("additionalProperties", True) is False:
                    problems.append(f"unexpected argument '{key}'")
                continue
            expected = props[key].get("type")
            types = expected if isinstance(expected, list) else [expected] if expected else []
            if types and not any(_type_ok(value, t) for t in types):
                problems.append(f"'{key}' should be {expected}, got {type(value).__name__}")
            if "enum" in props[key] and value not in props[key]["enum"]:
                problems.append(f"'{key}' must be one of {props[key]['enum']}")
        return problems

    # ---------------------------------------------------------------- execution
    def execute(self, call: ToolCall) -> ToolResult:
        spec = self._tools[call.name]
        start = time.perf_counter()
        try:
            out = spec.fn(**call.args)
            if inspect.iscoroutine(out):
                raise TypeError("async tool functions must be wrapped before registering")
            ok = not (isinstance(out, dict) and out.get("error"))   # tools may report expected failures
            return ToolResult(call.id, call.name, call.args, ok, out,
                              None if ok else "tool_error", (time.perf_counter() - start) * 1000)
        except Exception as exc:  # a crash in one tool must not kill the agent
            return ToolResult(call.id, call.name, call.args, False,
                              {"error": "tool_error", "message": f"{type(exc).__name__}: {exc}"},
                              "tool_error", (time.perf_counter() - start) * 1000)


def _type_ok(value: Any, json_type: str) -> bool:
    if json_type in ("integer", "number") and isinstance(value, bool):
        return False
    return isinstance(value, _JSON_TYPES.get(json_type, object))
