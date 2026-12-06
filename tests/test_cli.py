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
