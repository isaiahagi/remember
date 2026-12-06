"""Local HTTP server.

 * Memory-augmented OpenAI-compatible proxy: point any client at it instead of your model server.
   POST /v1/chat/completions gets relevant memories injected and new facts stored in the background;
   every other /v1/* call is forwarded untouched.
 * REST API for managing memories: /memories, /search, /health.

Binds to 127.0.0.1 by default. Nothing leaves your machine except calls to the upstream you choose.
"""
from __future__ import annotations

import hmac
import http.client
import json
import logging
import re
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from .engine import Memory, _text_of
from .llm import resolve_base_url
from .store import AmbiguousId

log = logging.getLogger("remember.server")
CHAT_PATHS = ("/v1/chat/completions", "/api/chat")   # OpenAI-style and Ollama-native chat
MAX_BODY = 16 * 1024 * 1024   # bytes; requests larger than this get 413
HOP = {"connection", "keep-alive", "transfer-encoding", "content-length", "te", "trailer", "upgrade",
       "proxy-authenticate", "proxy-authorization", "host", "content-encoding"}


def recall_query(messages: list[dict[str, Any]], short_words: int = 8) -> str:
    """Text to search memory with: the last user message, plus the one before it when the last is a short
    follow-up ("what about the second one?") that would match nothing on its own."""
    users = [_text_of(m.get("content")) for m in messages if m.get("role") == "user"]
    users = [u for u in users if u.strip()]
    if not users:
        return ""
    if len(users[-1].split()) < short_words and len(users) > 1:
        return users[-2] + "\n" + users[-1]
    return users[-1]


def inject_memory(messages: list[dict[str, Any]], block: str) -> list[dict[str, Any]]:
    """Return a copy of messages with the memory block merged into the system prompt."""
    msgs = [dict(m) for m in messages]
    if msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
        msgs[0]["content"] = msgs[0]["content"].rstrip() + "\n\n" + block
    else:
        msgs.insert(0, {"role": "system", "content": block})
    return msgs


class BadRequest(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], memory: Memory, upstream: str, *, recall_limit: int = 5,
                 api_key: Optional[str] = None):
        super().__init__(addr, Handler)
        self.memory = memory
        self.upstream = urllib.parse.urlsplit(resolve_base_url(upstream))
        self.recall_limit = recall_limit
        self.api_key = api_key
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="remember-extract")

    def server_close(self) -> None:
        super().server_close()
        self.worker.shutdown(wait=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: Server

    def log_message(self, fmt: str, *args: Any) -> None:
        log.info("%s %s", self.address_string(), fmt % args)

    # ---- plumbing -----------------------------------------------------
    def _body(self) -> bytes:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise BadRequest("invalid Content-Length")
        if n < 0 or n > MAX_BODY:
            raise BadRequest(f"body too large (limit {MAX_BODY} bytes)", 413)
        return self.rfile.read(n) if n else b""

    def _json(self, status: int, obj: Any) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _ns(self, q: Optional[dict] = None, body: Optional[dict] = None) -> str:
        return (self.headers.get("X-Remember-Namespace") or (q or {}).get("namespace", [None])[0]
                or (body or {}).get("namespace") or (body or {}).get("user") or self.server.memory.namespace)

    def _authorized(self) -> bool:
        key = self.server.api_key
        if not key:
            return True
        auth = self.headers.get("Authorization") or ""
        given = self.headers.get("X-Remember-Key") or (auth[7:] if auth.lower().startswith("bearer ") else "")
        return hmac.compare_digest(given.encode(), key.encode())

    def do_GET(self) -> None: self._route("GET")
    def do_POST(self) -> None: self._route("POST")
    def do_PATCH(self) -> None: self._route("PATCH")
    def do_PUT(self) -> None: self._route("PATCH")
    def do_DELETE(self) -> None: self._route("DELETE")

    def _route(self, method: str) -> None:
        url = urllib.parse.urlsplit(self.path)
        path, q = url.path.rstrip("/") or "/", urllib.parse.parse_qs(url.query)
        try:
            if path == "/health":
                return self._json(200, {"ok": True})
            if not self._authorized():
                return self._json(401, {"error": "missing or invalid API key (Authorization: Bearer <key> or X-Remember-Key)"})
            if path == "/memories" or path.startswith("/memories/") or path == "/search":
                return self._rest(method, path, q)
            if path in CHAT_PATHS and method == "POST":
                return self._chat()
            return self._forward(method, self.path, self._body())
        except BadRequest as e:
            self.close_connection = True      # unread body may still be on the wire
            self._json(e.status, {"error": str(e)})
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as e:  # never kill the server on a bad request
            log.exception("request failed")
            try:
                self._json(500, {"error": str(e)})
            except OSError:
                self.close_connection = True

    # ---- REST ---------------------------------------------------------
    def _rest(self, method: str, path: str, q: dict) -> None:
        mem = self.server.memory
        raw = self._body() if method in ("POST", "PATCH") else b""
        try:
            body = json.loads(raw) if raw else {}
            if not isinstance(body, dict):
                raise ValueError
        except ValueError:
            return self._json(400, {"error": "body must be a JSON object"})
        ns = self._ns(q, body)
        try:
            if path == "/search" and method in ("GET", "POST"):
                query = body.get("query") or (q.get("q") or q.get("query") or [""])[0]
                limit = int(body.get("limit") or (q.get("limit") or [5])[0])
                return self._json(200, {"results": [r.to_dict() for r in mem.search(query, namespace=ns, limit=limit)]})
            if path == "/memories":
                if method == "GET":
                    items = mem.list(namespace=ns, limit=int((q.get("limit") or [50])[0]),
                                     offset=int((q.get("offset") or [0])[0]))
                    return self._json(200, {"memories": [i.to_dict() for i in items]})
                if method == "POST":
                    if not str(body.get("content", "")).strip():
                        return self._json(400, {"error": "content is required"})
                    it = mem.add(body["content"], namespace=ns, kind=body.get("kind", "fact"),
                                 importance=body.get("importance", 0.5), source=body.get("source"))
                    return self._json(201, it.to_dict())
            m = re.fullmatch(r"/memories/([\w-]+)", path)
            if m:
                mid = m.group(1)
                if method == "GET":
                    it = mem.get(mid)
                    return self._json(200, it.to_dict()) if it else self._json(404, {"error": "not found"})
                if method == "PATCH":
                    it = mem.update(mid, content=body.get("content"), kind=body.get("kind"),
                                    importance=body.get("importance"))
                    return self._json(200, it.to_dict()) if it else self._json(404, {"error": "not found"})
                if method == "DELETE":
                    return self._json(200, {"deleted": True}) if mem.delete(mid) else self._json(404, {"error": "not found"})
        except AmbiguousId as e:
            return self._json(409, {"error": str(e)})
        except (ValueError, TypeError) as e:      # includes SecretDetected
            return self._json(400, {"error": str(e)})
        self._json(405, {"error": "method not allowed"})

    # ---- proxy --------------------------------------------------------
    def _chat(self) -> None:
        raw = self._body()
        try:
            body = json.loads(raw)
            msgs = body["messages"]
            assert isinstance(msgs, list)
        except (ValueError, KeyError, AssertionError):
            return self._forward("POST", self.path, raw)  # not something we understand; stay transparent

        mem, disabled = self.server.memory, self.headers.get("X-Remember-Disable")
        ns = self._ns(body=body)
        user_text = next((_text_of(m.get("content")) for m in reversed(msgs) if m.get("role") == "user"), "")
        if not disabled and user_text.strip():
            try:
                block = mem.recall(recall_query(msgs), namespace=ns, limit=self.server.recall_limit)
                if block:
                    body["messages"] = inject_memory(msgs, block)
                    raw = json.dumps(body).encode()
            except Exception:
                log.exception("recall failed; forwarding request unchanged")
            self.server.worker.submit(self._extract, user_text, ns, str(body.get("model") or ""))
        self._forward("POST", self.path, raw)

    def _extract(self, text: str, ns: str, model: str) -> None:
        try:
            mem = self.server.memory
            if mem.llm is not None and not mem.extract_model:
                mem.extract_model = model or None   # default: reuse the model the client is chatting with
            for ev in mem.observe(text, namespace=ns, source=model or None):
                log.info("memory %s: %s", ev["action"], ev["memory"]["content"])
        except Exception:
            log.exception("background extraction failed")

    def _forward(self, method: str, path: str, body: bytes) -> None:
        up = self.server.upstream
        base = up.path.rstrip("/")
        rel = path[len("/v1"):] if path.startswith("/v1") else path
        target = path if path.startswith("/api/") else base + rel   # Ollama-native API lives at the origin root
        Conn = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        headers = {k: v for k, v in self.headers.items()
                   if k.lower() not in HOP and not k.lower().startswith("x-remember")}
        headers["Content-Length"] = str(len(body))
        conn = Conn(up.hostname, up.port or (443 if up.scheme == "https" else 80), timeout=600)
        try:
            conn.request(method, target, body=body or None, headers=headers)
            resp = conn.getresponse()
        except OSError as e:
            conn.close()
            return self._json(502, {"error": f"upstream {up.geturl()} unreachable: {e}"})
        try:
            self.send_response(resp.status)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        finally:
            conn.close()


def serve(memory: Memory, upstream: str, host: str = "127.0.0.1", port: int = 8765, **kw: Any) -> Server:
    expired = memory.purge_expired()
    if expired:
        log.info("purged %d expired memories", expired)
    return Server((host, port), memory, upstream, **kw)
