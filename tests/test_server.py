import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from remember import Memory
from remember.server import inject_memory, serve


class Upstream(BaseHTTPRequestHandler):
    """Fake Ollama/LM Studio: echoes what it received; streams SSE when asked."""
    seen: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        data = json.dumps({"data": [{"id": "fake-model"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Upstream.seen.append((self.path, body, self.headers.get("Authorization")))
        if self.path.endswith("/chat/completions") and body.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for w in ("Hel", "lo"):
                self.wfile.write(f'data: {{"choices":[{{"delta":{{"content":"{w}"}}}}]}}\n\n'.encode()); self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            return
        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)


@pytest.fixture
def stack(tmp_path):
    Upstream.seen = []
    up = HTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    mem = Memory(str(tmp_path / "s.db"), extract="heuristic")
    srv = serve(mem, f"http://127.0.0.1:{up.server_port}/v1", port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, mem
    srv.shutdown(); srv.server_close(); up.shutdown(); mem.close()


def call(srv, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.request(method, path, json.dumps(body) if body is not None else None,
              {"Content-Type": "application/json", **(headers or {})})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, (json.loads(data) if data and r.getheader("Content-Type", "").startswith("application/json") else data)


def test_inject_memory_merges_into_system_prompt():
    out = inject_memory([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}], "MEM")
    assert out[0]["content"] == "Be brief.\n\nMEM" and len(out) == 2
    out = inject_memory([{"role": "user", "content": "hi"}], "MEM")
    assert out[0] == {"role": "system", "content": "MEM"}


def test_chat_injects_memory_and_learns(stack):
    srv, mem = stack
    mem.add("The user's cat is named Whiskers", importance=0.8)
    status, body = call(srv, "POST", "/v1/chat/completions",
                        {"model": "m", "messages": [{"role": "user", "content": "What is my cat called? Also, my name is Sam."}]},
                        {"Authorization": "Bearer abc"})
    assert status == 200 and body["choices"][0]["message"]["content"] == "ok"
    path, sent, auth = Upstream.seen[-1]
    assert path == "/v1/chat/completions" and auth == "Bearer abc"
    assert sent["messages"][0]["role"] == "system" and "Whiskers" in sent["messages"][0]["content"]
    srv.worker.shutdown(wait=True)                              # wait for background extraction
    assert any("Sam" in m.content for m in mem.list())


def test_streaming_passthrough(stack):
    srv, mem = stack
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.request("POST", "/v1/chat/completions", json.dumps({"model": "m", "stream": True,
              "messages": [{"role": "user", "content": "hi"}]}), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read().decode()
    assert r.status == 200 and "Hel" in data and data.rstrip().endswith("[DONE]")


def test_disable_header_skips_memory_and_learning(stack):
    srv, mem = stack
    mem.add("The user's cat is named Whiskers")
    call(srv, "POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "my cat? My name is Zed"}]},
         {"X-Remember-Disable": "1"})
    assert Upstream.seen[-1][1]["messages"] == [{"role": "user", "content": "my cat? My name is Zed"}]
    srv.worker.shutdown(wait=True)
    assert not any("Zed" in m.content for m in mem.list())


def test_other_v1_routes_forwarded(stack):
    srv, _ = stack
    status, body = call(srv, "GET", "/v1/models")
    assert status == 200 and body["data"][0]["id"] == "fake-model"


def test_upstream_down_gives_502(tmp_path):
    mem = Memory(str(tmp_path / "x.db"))
    srv = serve(mem, "http://127.0.0.1:9/v1", port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        status, body = call(srv, "POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        assert status == 502 and "unreachable" in body["error"]
    finally:
        srv.shutdown(); srv.server_close(); mem.close()


def test_rest_crud_and_namespaces(stack):
    srv, _ = stack
    s, created = call(srv, "POST", "/memories", {"content": "The user likes jazz", "importance": 0.9})
    assert s == 201
    mid = created["id"]
    assert call(srv, "GET", f"/memories/{mid}")[1]["content"] == "The user likes jazz"
    assert call(srv, "PATCH", f"/memories/{mid}", {"content": "The user likes bebop jazz"})[1]["content"].endswith("bebop jazz")
    assert call(srv, "POST", "/search", {"query": "bebop"})[1]["results"][0]["id"] == mid
    assert call(srv, "GET", "/search?q=bebop&limit=1")[1]["results"][0]["id"] == mid
    call(srv, "POST", "/memories", {"content": "bob likes rock"}, {"X-Remember-Namespace": "bob"})
    assert len(call(srv, "GET", "/memories")[1]["memories"]) == 1
    assert len(call(srv, "GET", "/memories", headers={"X-Remember-Namespace": "bob"})[1]["memories"]) == 1
    assert call(srv, "DELETE", f"/memories/{mid}")[0] == 200
    assert call(srv, "GET", f"/memories/{mid}")[0] == 404
    assert call(srv, "POST", "/memories", {"content": ""})[0] == 400
    assert call(srv, "GET", "/health")[1]["ok"] is True


def test_oversized_body_rejected_with_413(stack):
    srv, _ = stack
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.putrequest("POST", "/memories"); c.putheader("Content-Length", str(10**9)); c.endheaders()
    r = c.getresponse()
    assert r.status == 413 and b"too large" in r.read()


def test_garbage_content_length_rejected(stack):
    srv, _ = stack
    c = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
    c.putrequest("POST", "/memories"); c.putheader("Content-Length", "abc"); c.endheaders()
    assert c.getresponse().status == 400


def test_api_key_protects_rest_and_proxy(tmp_path):
    Upstream.seen = []
    up = HTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    mem = Memory(str(tmp_path / "k.db"), extract="off")
    srv = serve(mem, f"http://127.0.0.1:{up.server_port}/v1", port=0, api_key="s3cret")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert call(srv, "GET", "/health")[0] == 200
        assert call(srv, "GET", "/memories")[0] == 401
        assert call(srv, "GET", "/memories", headers={"Authorization": "Bearer wrong"})[0] == 401
        assert call(srv, "GET", "/memories", headers={"Authorization": "Bearer s3cret"})[0] == 200
        assert call(srv, "GET", "/memories", headers={"X-Remember-Key": "s3cret"})[0] == 200
        chat = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        assert call(srv, "POST", "/v1/chat/completions", chat)[0] == 401
        assert Upstream.seen == []                       # nothing reached the model without the key
        assert call(srv, "POST", "/v1/chat/completions", chat, {"Authorization": "Bearer s3cret"})[0] == 200
    finally:
        srv.shutdown(); srv.server_close(); up.shutdown(); mem.close()


def test_ollama_native_api_chat_gets_memory(stack):
    srv, mem = stack
    mem.add("The user's favourite editor is Neovim", importance=0.8)
    status, _ = call(srv, "POST", "/api/chat", {"model": "m", "stream": False,
                     "messages": [{"role": "user", "content": "which editor do I like?"}]})
    assert status == 200
    path, sent, _ = Upstream.seen[-1]
    assert path == "/api/chat"                    # origin-root path, not /v1/api/chat
    assert "Neovim" in sent["messages"][0]["content"]


def test_recall_query_uses_previous_turn_for_short_followups():
    from remember.server import recall_query
    msgs = [{"role": "user", "content": "Tell me about my guitar collection please"},
            {"role": "assistant", "content": "You own two."},
            {"role": "user", "content": "which is older?"}]
    assert "guitar" in recall_query(msgs)
    long_followup = msgs[:-1] + [{"role": "user", "content": "Please plan a full week of meals for my family of five"}]
    assert "guitar" not in recall_query(long_followup)
    assert recall_query([{"role": "system", "content": "x"}]) == ""


def test_short_followup_finds_memory_via_previous_turn(stack):
    srv, mem = stack
    mem.add("The user owns a vintage Gibson guitar", importance=0.8)
    call(srv, "POST", "/v1/chat/completions", {"model": "m", "messages": [
        {"role": "user", "content": "Tell me about my guitar"}, {"role": "assistant", "content": "Sure."},
        {"role": "user", "content": "how old is it?"}]})
    assert "Gibson" in Upstream.seen[-1][1]["messages"][0]["content"]


def test_serve_purges_expired_memories_on_startup(tmp_path):
    import time
    mem = Memory(str(tmp_path / "p.db"))
    it = mem.add("The user has a meeting at noon", ttl_days=1)
    mem.store.update(it.id, expires_at=time.time() - 10)
    srv = serve(mem, "http://127.0.0.1:9/v1", port=0)
    try:
        assert mem.get(it.id) is None
    finally:
        srv.server_close(); mem.close()
