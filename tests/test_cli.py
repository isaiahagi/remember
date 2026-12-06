import json

from remember.cli import main


def run(db, *args, capsys):
    rc = main(["--db", str(db), *args])
    return rc, capsys.readouterr().out


def test_cli_full_lifecycle(tmp_path, capsys):
    db = tmp_path / "c.db"
    rc, out = run(db, "--json", "add", "The user prefers dark mode", "--kind", "preference", capsys=capsys)
    mid = json.loads(out)[0]["id"]
    assert rc == 0

    _, out = run(db, "--json", "search", "dark mode", capsys=capsys)
    assert json.loads(out)[0]["id"] == mid

    rc, out = run(db, "edit", mid[:6], "The user prefers light mode", capsys=capsys)
    assert rc == 0 and "light mode" in out
    _, out = run(db, "get", mid, capsys=capsys)
    assert "dark mode -> The user prefers light mode" in out        # history shows the edit

    _, out = run(db, "observe", "My name is Sam", capsys=capsys)
    assert "added" in out
    _, out = run(db, "recall", "what is my name", capsys=capsys)
    assert "Sam" in out

    run(db, "export", str(tmp_path / "x.jsonl"), capsys=capsys)
    assert len((tmp_path / "x.jsonl").read_text().splitlines()) == 2

    rc, out = run(db, "rm", mid, capsys=capsys)
    assert rc == 0 and "deleted" in out
    assert run(db, "rm", mid, capsys=capsys)[0] == 1
    assert run(db, "clear", capsys=capsys)[0] == 1            # refuses without --yes
    rc, out = run(db, "clear", "--yes", capsys=capsys)
    assert "deleted 1" in out
    assert "(no memories)" in run(db, "list", capsys=capsys)[1]


def test_cli_stats_output(tmp_path, capsys):
    db = tmp_path / "s.db"
    run(db, "add", "likes tea", "--ttl-days", "5", capsys=capsys)
    _, out = run(db, "stats", capsys=capsys)
    assert "memories: 1" in out and "expiring: 1" in out and "by kind:" in out
    _, out = run(db, "--json", "stats", capsys=capsys)
    assert json.loads(out)["total"] == 1


def test_cli_consolidate_and_prune(tmp_path, capsys):
    db = tmp_path / "cp.db"
    from remember import Memory
    with Memory(str(db)) as m:
        m.add("The user plays classical guitar", dedupe=False)
        m.add("The user plays classical guitar daily", dedupe=False)
    _, out = run(db, "consolidate", "--dry-run", capsys=capsys)
    assert "1 duplicate(s) found" in out
    _, out = run(db, "consolidate", capsys=capsys)
    assert "1 duplicate(s) merged" in out
    _, out = run(db, "prune", "--older-than-days", "1", capsys=capsys)
    assert "0 stale" in out


def test_cli_repair_and_backup(tmp_path, capsys):
    db = tmp_path / "r.db"
    run(db, "add", "The user likes tea", capsys=capsys)
    rc, out = run(db, "repair", capsys=capsys)
    assert rc == 0 and "database healthy" in out
    rc, out = run(db, "backup", str(tmp_path / "bk.db"), capsys=capsys)
    assert rc == 0 and (tmp_path / "bk.db").exists()
    assert run(db, "backup", str(tmp_path / "bk.db"), capsys=capsys)[0] == 1   # exists -> error


def test_cli_doctor_without_model_server(tmp_path, capsys):
    rc, out = run(tmp_path / "d.db", "doctor", capsys=capsys)
    assert rc == 0 and "database integrity" in out and "no model server configured" in out


def test_cli_doctor_with_fake_server(tmp_path, capsys):
    import threading
    from http.server import HTTPServer
    from test_server import Upstream
    up = HTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{up.server_port}/v1"
    try:
        rc, out = run(tmp_path / "d.db", "--base-url", url, "--extract-model", "fake-model", "doctor", capsys=capsys)
        assert rc == 0 and "reachable, 1 model(s)" in out and "extract model 'fake-model' available" in out
        rc, out = run(tmp_path / "d.db", "--base-url", url, "--extract-model", "nope", "doctor", capsys=capsys)
        assert rc == 1 and "FAIL" in out
    finally:
        up.shutdown()
    rc, out = run(tmp_path / "d.db", "--base-url", "http://127.0.0.1:9/v1", "doctor", capsys=capsys)
    assert rc == 1 and "unreachable" in out


def test_cli_markdown_export(tmp_path, capsys):
    db = tmp_path / "m.db"
    run(db, "add", "The user prefers dark mode", "--kind", "preference", capsys=capsys)
    run(db, "add", "The user lives in Oslo", capsys=capsys)
    rc, out = run(db, "export", str(tmp_path / "mem.md"), capsys=capsys)
    text = (tmp_path / "mem.md").read_text(encoding="utf-8")
    assert "(md)" in out and "### preference" in text and "- The user lives in Oslo" in text
    assert run(db, "export", str(tmp_path / "x.txt"), "--format", "md", capsys=capsys)[0] == 0


def test_cli_kind_and_namespace_filters(tmp_path, capsys):
    db = tmp_path / "f.db"
    run(db, "add", "The user prefers dark mode", "--kind", "preference", capsys=capsys)
    run(db, "-n", "bob", "add", "bob prefers light mode", "--kind", "preference", capsys=capsys)
    run(db, "add", "The user mode of transport is bike", capsys=capsys)
    _, out = run(db, "--json", "search", "mode", "--kind", "preference", capsys=capsys)
    assert [d["content"] for d in json.loads(out)] == ["The user prefers dark mode"]
    _, out = run(db, "--json", "search", "mode", "--all", "--kind", "preference", capsys=capsys)
    assert len(json.loads(out)) == 2
    _, out = run(db, "--json", "list", "--kind", "fact", "--order", "oldest", capsys=capsys)
    assert len(json.loads(out)) == 1


def test_log_level_flag(tmp_path, capsys):
    import logging
    rc, _ = run(tmp_path / "l.db", "--log-level", "debug", "stats", capsys=capsys)
    assert rc == 0 and logging.getLogger().level == logging.DEBUG
    run(tmp_path / "l.db", "stats", capsys=capsys)
    assert logging.getLogger().level == logging.WARNING
