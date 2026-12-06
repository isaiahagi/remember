import json

import pytest

from remember.cli import main
from remember.config import load_config


def write_cfg(tmp_path, monkeypatch, data):
    p = tmp_path / "cfg.json"
    p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    monkeypatch.setenv("REMEMBER_CONFIG", str(p))
    return p


def test_missing_config_is_empty(tmp_path):
    assert load_config(str(tmp_path / "nope.json")) == {}


def test_config_supplies_namespace_and_db(tmp_path, monkeypatch, capsys):
    db = tmp_path / "from-config.db"
    write_cfg(tmp_path, monkeypatch, {"namespace": "alice", "db": str(db)})
    assert main(["--json", "add", "The user likes tea"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["namespace"] == "alice" and db.exists()


def test_flag_beats_env_beats_config(tmp_path, monkeypatch, capsys):
    write_cfg(tmp_path, monkeypatch, {"namespace": "cfg", "db": str(tmp_path / "c.db")})
    monkeypatch.setenv("REMEMBER_NAMESPACE", "env")
    main(["--json", "add", "x1 fact"]); assert json.loads(capsys.readouterr().out)[0]["namespace"] == "env"
    main(["-n", "flag", "--json", "add", "x2 fact"]); assert json.loads(capsys.readouterr().out)[0]["namespace"] == "flag"


@pytest.mark.parametrize("bad", ["{not json", "[1,2]", '{"nmaespace": "typo"}'])
def test_bad_config_gives_clear_error(tmp_path, monkeypatch, capsys, bad):
    write_cfg(tmp_path, monkeypatch, bad)
    assert main(["list"]) == 2
    assert "config" in capsys.readouterr().err
