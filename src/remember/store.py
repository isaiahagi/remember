"""SQLite storage layer: one file, FTS5 full-text index, optional vectors, audit history."""
from __future__ import annotations

import os
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    seq           INTEGER PRIMARY KEY AUTOINCREMENT,
    id            TEXT NOT NULL UNIQUE,
    namespace     TEXT NOT NULL DEFAULT 'default',
    content       TEXT NOT NULL,
    kind          TEXT NOT NULL DEFAULT 'fact',
    importance    REAL NOT NULL DEFAULT 0.5,
    source        TEXT,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL,
    last_accessed REAL,
    access_count  INTEGER NOT NULL DEFAULT 0,
    embedding     BLOB,
    embed_model   TEXT
);
CREATE INDEX IF NOT EXISTS idx_mem_ns ON memories(namespace, updated_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content, content='memories', content_rowid='seq', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS mem_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content) VALUES (new.seq, new.content);
END;
CREATE TRIGGER IF NOT EXISTS mem_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES ('delete', old.seq, old.content);
END;
CREATE TRIGGER IF NOT EXISTS mem_au AFTER UPDATE OF content ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content) VALUES ('delete', old.seq, old.content);
    INSERT INTO memories_fts(rowid, content) VALUES (new.seq, new.content);
END;

CREATE TABLE IF NOT EXISTS history (
    seq       INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id TEXT NOT NULL,
    event     TEXT NOT NULL,
    old       TEXT,
    new       TEXT,
    ts        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hist_mem ON history(memory_id);
"""

# Schema upgrades, applied in order to databases whose PRAGMA user_version is lower.
# Version 1 is the base SCHEMA above; never edit an entry once released, add a new one.
MIGRATIONS: dict[int, str] = {
    2: "ALTER TABLE memories ADD COLUMN expires_at REAL",
}
LATEST_VERSION = 1 + len(MIGRATIONS)


class SchemaTooNew(RuntimeError):
    pass


UPDATABLE = {"content", "kind", "importance", "source", "namespace", "expires_at"}


@dataclass
class MemoryItem:
    id: str
    content: str
    namespace: str = "default"
    kind: str = "fact"
    importance: float = 0.5
    source: Optional[str] = None
    created_at: float = 0.0
    updated_at: float = 0.0
    last_accessed: Optional[float] = None
    access_count: int = 0
    expires_at: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_COLS = "id, content, namespace, kind, importance, source, created_at, updated_at, last_accessed, access_count, expires_at"


def _row_to_item(r: sqlite3.Row) -> MemoryItem:
    return MemoryItem(**{k: r[k] for k in r.keys() if k in MemoryItem.__dataclass_fields__})


class AmbiguousId(KeyError):
    pass


class Store:
    def __init__(self, path: str = ":memory:"):
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._lock = threading.RLock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        if path != ":memory:":
            self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        with self._lock:
            ver = self._db.execute("PRAGMA user_version").fetchone()[0] or 1
            if ver > LATEST_VERSION:
                raise SchemaTooNew(f"{self.path} has schema v{ver}; this build understands up to v{LATEST_VERSION}. "
                                   "Upgrade remember.")
            for v in sorted(MIGRATIONS):
                if v > ver:
                    try:
                        with self._db:
                            self._db.execute(MIGRATIONS[v])
                    except sqlite3.OperationalError as e:      # column already there (legacy/unversioned db)
                        if "duplicate column" not in str(e):
                            raise
                    ver = v
            self._db.execute(f"PRAGMA user_version = {ver}")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ---- writes -------------------------------------------------------
    def insert(self, content: str, namespace: str = "default", kind: str = "fact",
               importance: float = 0.5, source: Optional[str] = None,
               created_at: Optional[float] = None, id: Optional[str] = None,
               expires_at: Optional[float] = None) -> MemoryItem:
        now = time.time()
        ts = created_at if created_at is not None else now
        mid = id or uuid.uuid4().hex[:12]
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO memories(id, namespace, content, kind, importance, source, created_at, updated_at, expires_at)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (mid, namespace, content, kind, float(importance), source, ts, ts, expires_at),
            )
            self._log(mid, "add", None, content)
        return self.get(mid)  # type: ignore[return-value]

    def update(self, mid: str, **fields: Any) -> Optional[MemoryItem]:
        bad = set(fields) - UPDATABLE
        if bad:
            raise ValueError(f"cannot update fields: {sorted(bad)}")
        with self._lock, self._db:
            cur = self.get(mid)
            if cur is None:
                return None
            fields = {k: v for k, v in fields.items() if v is not None}
            if not fields:
                return cur
            sets = ", ".join(f"{k}=?" for k in fields)
            self._db.execute(f"UPDATE memories SET {sets}, updated_at=? WHERE id=?",
                             (*fields.values(), time.time(), cur.id))
            if "content" in fields and fields["content"] != cur.content:
                # content changed -> stale vector
                self._db.execute("UPDATE memories SET embedding=NULL, embed_model=NULL WHERE id=?", (cur.id,))
                self._log(cur.id, "update", cur.content, fields["content"])
        return self.get(cur.id)

    def delete(self, mid: str) -> bool:
        with self._lock, self._db:
            cur = self.get(mid)
            if cur is None:
                return False
            self._db.execute("DELETE FROM memories WHERE id=?", (cur.id,))
            self._log(cur.id, "delete", cur.content, None)
        return True

    def clear(self, namespace: Optional[str] = None) -> int:
        where = " WHERE namespace=?" if namespace else ""
        args = (namespace,) if namespace else ()
        with self._lock, self._db:
            rows = self._db.execute("SELECT id, content FROM memories" + where, args).fetchall()
            for r in rows:
                self._log(r["id"], "delete", r["content"], None)
            self._db.execute("DELETE FROM memories" + where, args)
            return len(rows)

    def purge_expired(self) -> int:
        with self._lock, self._db:
            rows = self._db.execute("SELECT id, content FROM memories WHERE expires_at IS NOT NULL AND expires_at <= ?",
                                    (time.time(),)).fetchall()
            for r in rows:
                self._log(r["id"], "expire", r["content"], None)
                self._db.execute("DELETE FROM memories WHERE id=?", (r["id"],))
            return len(rows)

    def find_prefix(self, namespace: str, prefix: str) -> Optional[MemoryItem]:
        """Newest memory in a namespace whose content starts with `prefix` (attribute slots)."""
        esc = prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            r = self._db.execute(
                f"SELECT {_COLS} FROM memories WHERE namespace=? AND content LIKE ? ESCAPE '\\' "
                "ORDER BY updated_at DESC LIMIT 1", (namespace, esc + "%")).fetchone()
        return _row_to_item(r) if r else None

    def touch(self, ids: Iterable[str]) -> None:
        now = time.time()
        with self._lock, self._db:
            self._db.executemany(
                "UPDATE memories SET last_accessed=?, access_count=access_count+1 WHERE id=?",
                [(now, i) for i in ids])

    def set_embedding(self, mid: str, blob: bytes, model: str) -> None:
        with self._lock, self._db:
            self._db.execute("UPDATE memories SET embedding=?, embed_model=? WHERE id=?", (blob, model, mid))

    def _log(self, mid: str, event: str, old: Optional[str], new: Optional[str]) -> None:
        self._db.execute("INSERT INTO history(memory_id, event, old, new, ts) VALUES (?,?,?,?,?)",
                         (mid, event, old, new, time.time()))

    # ---- reads --------------------------------------------------------
    def get(self, mid: str) -> Optional[MemoryItem]:
        """Fetch by exact id or unique id prefix."""
        with self._lock:
            r = self._db.execute(f"SELECT {_COLS} FROM memories WHERE id=?", (mid,)).fetchone()
            if r is None and len(mid) >= 4:
                rows = self._db.execute(f"SELECT {_COLS} FROM memories WHERE id LIKE ? LIMIT 2",
                                        (mid.replace("%", "").replace("_", "") + "%",)).fetchall()
                if len(rows) > 1:
                    raise AmbiguousId(f"id prefix '{mid}' is ambiguous")
                r = rows[0] if rows else None
        return _row_to_item(r) if r else None

    def list(self, namespace: Optional[str] = None, kind: Optional[str] = None,
             limit: int = 50, offset: int = 0, order: str = "recent") -> list[MemoryItem]:
        order_sql = {"recent": "updated_at DESC", "oldest": "created_at ASC",
                     "important": "importance DESC, updated_at DESC"}.get(order, "updated_at DESC")
        where, args = [], []
        if namespace:
            where.append("namespace=?"); args.append(namespace)
        if kind:
            where.append("kind=?"); args.append(kind)
        sql = f"SELECT {_COLS} FROM memories" + (" WHERE " + " AND ".join(where) if where else "")
        sql += f" ORDER BY {order_sql} LIMIT ? OFFSET ?"
        with self._lock:
            rows = self._db.execute(sql, (*args, limit, offset)).fetchall()
        return [_row_to_item(r) for r in rows]

    def count(self, namespace: Optional[str] = None) -> int:
        with self._lock:
            if namespace:
                return self._db.execute("SELECT COUNT(*) FROM memories WHERE namespace=?", (namespace,)).fetchone()[0]
            return self._db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]

    def namespaces(self) -> list[tuple[str, int]]:
        with self._lock:
            return [(r[0], r[1]) for r in self._db.execute(
                "SELECT namespace, COUNT(*) FROM memories GROUP BY namespace ORDER BY 2 DESC")]

    def fts(self, match: str, namespace: Optional[str], limit: int = 50) -> list[tuple[str, float]]:
        """BM25 search. Returns [(id, score)] with higher = better."""
        if not match:
            return []
        sql = ("SELECT m.id, bm25(memories_fts) AS s FROM memories_fts "
               "JOIN memories m ON m.seq = memories_fts.rowid WHERE memories_fts MATCH ? "
               "AND (m.expires_at IS NULL OR m.expires_at > ?)")
        args: list[Any] = [match, time.time()]
        if namespace:
            sql += " AND m.namespace=?"; args.append(namespace)
        sql += " ORDER BY s LIMIT ?"; args.append(limit)
        with self._lock:
            return [(r["id"], -r["s"]) for r in self._db.execute(sql, args)]

    def embeddings(self, namespace: Optional[str], model: str) -> list[tuple[str, bytes]]:
        sql = ("SELECT id, embedding FROM memories WHERE embedding IS NOT NULL AND embed_model=? "
               "AND (expires_at IS NULL OR expires_at > ?)")
        args: list[Any] = [model, time.time()]
        if namespace:
            sql += " AND namespace=?"; args.append(namespace)
        with self._lock:
            return [(r["id"], r["embedding"]) for r in self._db.execute(sql, args)]

    def missing_embeddings(self, model: str) -> list[tuple[str, str]]:
        with self._lock:
            return [(r["id"], r["content"]) for r in self._db.execute(
                "SELECT id, content FROM memories WHERE embedding IS NULL OR embed_model IS NOT ?", (model,))]

    def check(self) -> list[str]:
        """Integrity problems, empty if healthy: SQLite structure plus FTS index vs table agreement."""
        problems: list[str] = []
        with self._lock:
            for (msg,) in self._db.execute("PRAGMA integrity_check"):
                if msg != "ok":
                    problems.append(f"sqlite: {msg}")
            try:
                self._db.execute("INSERT INTO memories_fts(memories_fts, rank) VALUES('integrity-check', 1)")
            except sqlite3.DatabaseError as e:
                problems.append(f"search index: {e}")
        return problems

    def rebuild_index(self) -> None:
        """Recreate the full-text index from the memories table."""
        with self._lock, self._db:
            self._db.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild')")

    def backup(self, dest: str) -> None:
        """Consistent copy of the live database (safe while the server is running)."""
        if os.path.exists(dest):
            raise FileExistsError(f"{dest} already exists")
        out = sqlite3.connect(dest)
        try:
            with self._lock:
                self._db.backup(out)
        finally:
            out.close()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            q = lambda sql, *a: self._db.execute(sql, a).fetchall()  # noqa: E731
            total, oldest, newest, embedded, expiring = q(
                "SELECT COUNT(*), MIN(created_at), MAX(updated_at), COUNT(embedding), COUNT(expires_at) FROM memories")[0]
            size = os.path.getsize(self.path) if self.path != ":memory:" and os.path.exists(self.path) else 0
            return {"total": total, "oldest": oldest, "newest": newest, "with_embeddings": embedded,
                    "with_expiry": expiring, "db_bytes": size,
                    "by_kind": {r[0]: r[1] for r in q("SELECT kind, COUNT(*) FROM memories GROUP BY kind")},
                    "by_namespace": {r[0]: r[1] for r in q("SELECT namespace, COUNT(*) FROM memories GROUP BY namespace")}}

    def history(self, mid: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._db.execute(
                "SELECT event, old, new, ts FROM history WHERE memory_id=? ORDER BY seq", (mid,))]
