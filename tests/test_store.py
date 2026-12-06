import sqlite3

import pytest

from remember.store import SchemaTooNew, Store


def test_fresh_db_gets_current_version(tmp_path):
    s = Store(str(tmp_path / "a.db"))
    assert s._db.execute("PRAGMA user_version").fetchone()[0] >= 1
    s.close()


def test_newer_schema_is_refused_not_corrupted(tmp_path):
    p = str(tmp_path / "b.db")
    Store(p).close()
    db = sqlite3.connect(p); db.execute("PRAGMA user_version = 99"); db.commit(); db.close()
    with pytest.raises(SchemaTooNew):
        Store(p)


def test_legacy_v1_db_without_version_opens(tmp_path):
    p = str(tmp_path / "c.db")
    s = Store(p); s.insert("kept"); s.close()
    db = sqlite3.connect(p); db.execute("PRAGMA user_version = 0"); db.commit(); db.close()
    s = Store(p)
    assert s.list()[0].content == "kept"
    s.close()
