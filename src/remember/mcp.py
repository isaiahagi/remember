"""Model Context Protocol server (stdio) so MCP-capable apps can use remember as a tool.

Works with Claude Desktop, Cursor, Continue, LM Studio's MCP support, and any other MCP client:

    {"mcpServers": {"remember": {"command": "remember", "args": ["mcp"]}}}

Implements the small subset needed for tools: initialize, ping, tools/list, tools/call (newline-delimited
JSON-RPC 2.0 over stdin/stdout). Logs go to stderr; stdout is reserved for the protocol.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Optional, TextIO

from . import __version__
from .engine import Memory

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {"name": "remember_search", "description": "Search long-term memory for facts relevant to a query.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}},
                     "required": ["query"]}},
    {"name": "remember_recall", "description": "Get a ready-to-use block of the most relevant memories for the current topic.",
     "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "remember_add", "description": "Save a durable fact, preference or note about the user for future conversations. "
                                             "Do not save secrets.",
     "inputSchema": {"type": "object", "properties": {
         "content": {"type": "string", "description": "One self-contained sentence."},
         "kind": {"type": "string", "enum": ["fact", "preference", "event", "note"], "default": "fact"},
         "importance": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5}}, "required": ["content"]}},
    {"name": "remember_update", "description": "Correct an existing memory by id.",
     "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}, "content": {"type": "string"}},
                     "required": ["id", "content"]}},
    {"name": "remember_delete", "description": "Forget a memory by id.",
     "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    {"name": "remember_list", "description": "List recent memories (id and text).",
     "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer", "default": 20}}}},
]


class ToolError(Exception):
    pass


def _fmt(items: list[Any]) -> str:
    return "\n".join(f"[{m.id}] {m.content}" for m in items) or "(none)"


class McpServer:
    def __init__(self, memory: Memory):
        self.memory = memory

    # ---- tools --------------------------------------------------------
    def call_tool(self, name: str, a: dict[str, Any]) -> str:
        m = self.memory
        try:
            if name == "remember_search":
                return _fmt([r.memory for r in m.search(str(a["query"]), limit=int(a.get("limit", 5)))])
            if name == "remember_recall":
                return m.recall(str(a["query"])) or "(nothing relevant)"
            if name == "remember_add":
                it = m.add(str(a["content"]), kind=a.get("kind", "fact"), importance=float(a.get("importance", 0.5)),
                           source="mcp")
                return f"saved [{it.id}] {it.content}"
            if name == "remember_update":
                it = m.update(str(a["id"]), content=str(a["content"]))
                if it is None:
                    raise ToolError(f"no memory with id {a['id']}")
                return f"updated [{it.id}] {it.content}"
            if name == "remember_delete":
                if not m.delete(str(a["id"])):
                    raise ToolError(f"no memory with id {a['id']}")
                return "deleted"
            if name == "remember_list":
                return _fmt(m.list(limit=int(a.get("limit", 20))))
        except KeyError as e:
            raise ToolError(f"missing argument {e}") from e
        except (ValueError, TypeError) as e:
            raise ToolError(str(e)) from e
        raise ToolError(f"unknown tool {name}")

    # ---- protocol -----------------------------------------------------
    def handle(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Process one JSON-RPC message; returns the response, or None for notifications."""
        mid, method = msg.get("id"), msg.get("method")
        is_note = "id" not in msg

        def ok(result: Any) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": mid, "result": result}

        def err(code: int, text: str) -> dict[str, Any]:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": text}}

        if method == "initialize":
            asked = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL_VERSION
            return ok({"protocolVersion": asked, "capabilities": {"tools": {}},
                       "serverInfo": {"name": "remember", "version": __version__}})
        if is_note:
            return None
        if method == "ping":
            return ok({})
        if method == "tools/list":
            return ok({"tools": TOOLS})
        if method == "tools/call":
            p = msg.get("params") or {}
            if p.get("name") not in {t["name"] for t in TOOLS}:
                return err(-32602, f"unknown tool {p.get('name')!r}")
            try:
                text, bad = self.call_tool(p["name"], p.get("arguments") or {}), False
            except ToolError as e:
                text, bad = str(e), True
            return ok({"content": [{"type": "text", "text": text}], "isError": bad})
        return err(-32601, f"method not found: {method}")

    def run(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                if not isinstance(msg, dict):
                    raise ValueError
            except ValueError:
                stdout.write(json.dumps({"jsonrpc": "2.0", "id": None,
                                         "error": {"code": -32700, "message": "parse error"}}) + "\n")
                stdout.flush()
                continue
            resp = self.handle(msg)
            if resp is not None:
                stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                stdout.flush()
