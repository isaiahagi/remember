import io
import json

from remember.mcp import McpServer


def rpc(srv, method, params=None, id=1):
    return srv.handle({"jsonrpc": "2.0", "id": id, "method": method, **({"params": params} if params else {})})


def call(srv, name, **args):
    r = rpc(srv, "tools/call", {"name": name, "arguments": args})["result"]
    return r["content"][0]["text"], r["isError"]


def test_initialize_and_tool_listing(mem):
    srv = McpServer(mem)
    r = rpc(srv, "initialize", {"protocolVersion": "2025-03-26"})["result"]
    assert r["protocolVersion"] == "2025-03-26" and r["serverInfo"]["name"] == "remember" and "tools" in r["capabilities"]
    assert srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = {t["name"] for t in rpc(srv, "tools/list")["result"]["tools"]}
    assert names == {"remember_search", "remember_recall", "remember_add", "remember_update", "remember_delete", "remember_list"}
    assert rpc(srv, "ping")["result"] == {}


def test_tool_roundtrip(mem):
    srv = McpServer(mem)
    text, bad = call(srv, "remember_add", content="The user is allergic to latex", importance=0.9)
    assert not bad and text.startswith("saved [")
    mid = text.split("[")[1].split("]")[0]
    assert "latex" in call(srv, "remember_search", query="latex allergy")[0]
    assert "latex" in call(srv, "remember_recall", query="latex")[0]
    assert mid in call(srv, "remember_list")[0]
    assert not call(srv, "remember_update", id=mid, content="The user is allergic to nuts")[1]
    assert "nuts" in mem.get(mid).content
    assert call(srv, "remember_delete", id=mid) == ("deleted", False)
    assert call(srv, "remember_delete", id=mid)[1] is True            # already gone -> tool error, not crash


def test_tool_errors_are_reported_not_raised(mem):
    srv = McpServer(mem)
    assert call(srv, "remember_search")[1] is True                    # missing argument
    text, bad = call(srv, "remember_add", content="my password is hunter22")
    assert bad and "refusing" in text                                 # secret guard applies over MCP too
    assert rpc(srv, "tools/call", {"name": "nope"})["error"]["code"] == -32602
    assert rpc(srv, "does/not/exist")["error"]["code"] == -32601


def test_stdio_loop_handles_garbage_and_blank_lines(mem):
    lines = ['', 'not json', json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}),
             json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}), '[1]']
    out = io.StringIO()
    McpServer(mem).run(io.StringIO("\n".join(lines) + "\n"), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r.get("id") for r in replies] == [None, 7, None]
    assert replies[0]["error"]["code"] == -32700 and replies[1]["result"] == {}
