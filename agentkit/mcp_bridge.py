"""
MCP client bridge: connect to an MCP server over stdio, discover its tools, and register
each one in our ToolRegistry so the from-scratch agent loop can call it.

Sequence (what to draw on a whiteboard):
  1. host starts the server process and opens stdio pipes       (transport)
  2. client -> server: initialize {protocolVersion, capabilities} (JSON-RPC request)
     server -> client: capabilities {tools, resources, prompts}  (capability negotiation)
     client -> server: notifications/initialized
  3. client -> server: tools/list   -> names, descriptions, inputSchema   (discovery)
  4. host converts those definitions into the model's tool format
  5. model emits a tool call -> host validates + checks policy
  6. client -> server: tools/call {name, arguments}
     server -> client: result {content, structuredContent, isError}
  7. host puts the result back in the conversation as a tool_result

Two kinds of failure:
  * protocol error: JSON-RPC error (unknown method, bad request, server crash)  -> raises here
  * tool error:     a normal result with isError=true (e.g. "movie not found")  -> shown to the model
"""

from __future__ import annotations

import asyncio
import json
import threading

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .tools import ToolRegistry, ToolSpec


class MCPToolSource:
    """Runs one MCP client session on a background event loop so the sync agent can use it."""

    def __init__(self, command: str, args: list[str], env: dict | None = None, cwd: str | None = None):
        self.params = StdioServerParameters(command=command, args=args, env=env, cwd=cwd)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.session: ClientSession | None = None
        self.server_info: dict = {}

    # ---------------------------------------------------------------- lifecycle
    # anyio requires a context to be closed by the same task that opened it, so one long-lived
    # task owns the connection and waits for a stop signal; tool calls are scheduled beside it.
    def __enter__(self) -> "MCPToolSource":
        self.thread.start()
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._owner = asyncio.run_coroutine_threadsafe(self._own_connection(), self.loop)
        self._ready.wait(60)
        if self._error:
            raise self._error
        return self

    def __exit__(self, *exc) -> None:
        try:
            self.loop.call_soon_threadsafe(self._stop.set)
            self._owner.result(15)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)

    async def _own_connection(self) -> None:
        self._stop = asyncio.Event()
        try:
            async with stdio_client(self.params) as (read, write):
                async with ClientSession(read, write) as session:
                    init = await session.initialize()     # handshake + capability negotiation
                    self.session = session
                    self.server_info = {"name": init.serverInfo.name, "version": init.serverInfo.version,
                                        "protocol": init.protocolVersion,
                                        "capabilities": init.capabilities.model_dump(exclude_none=True)}
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as e:  # surface startup failures to the caller
            self._error = e
            self._ready.set()

    def _run(self, coro, timeout: float = 60.0):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    # ---------------------------------------------------------------- discovery + calls
    def list_tools(self) -> list[dict]:
        result = self._run(self.session.list_tools())
        return [{"name": t.name, "description": t.description or "", "input_schema": t.inputSchema,
                 "read_only": bool(t.annotations and t.annotations.readOnlyHint)} for t in result.tools]

    def call_tool(self, name: str, arguments: dict) -> dict:
        result = self._run(self.session.call_tool(name, arguments))
        if result.structuredContent is not None:
            payload = result.structuredContent
            # FastMCP wraps non-dict returns as {"result": ...}
            if set(payload) == {"result"}:
                payload = payload["result"]
        else:
            text = "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")
            try:
                payload = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                payload = text
        if result.isError:
            return {"error": "tool_error", "message": payload if isinstance(payload, str) else json.dumps(payload)}
        return payload

    def register_into(self, registry: ToolRegistry) -> list[str]:
        names = []
        for t in self.list_tools():
            registry.register(ToolSpec(
                name=t["name"], description=t["description"], input_schema=t["input_schema"],
                fn=(lambda _n=t["name"], **kw: self.call_tool(_n, kw)),
                read_only=t["read_only"],
            ))
            names.append(t["name"])
        return names
