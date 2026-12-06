"""Command line interface: `remember add|search|list|get|edit|rm|clear|observe|export|import|reindex|stats|serve`."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
from typing import Any, Optional

from .config import load_config
from .engine import Memory, default_db_path
from .llm import LLMClient
from .store import AmbiguousId


def _fmt_time(ts: Optional[float]) -> str:
    return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "-"


def _print_items(items: list[dict[str, Any]], as_json: bool) -> None:
    if as_json:
        print(json.dumps(items, indent=2, ensure_ascii=False))
        return
    if not items:
        print("(no memories)")
    for d in items:
        extra = f"  score={d['score']}" if "score" in d else ""
        print(f"{d['id']}  [{d['kind']}, {d['importance']:.1f}, {_fmt_time(d['updated_at'])}]{extra}\n    {d['content']}")


def build_parser(cfg: Optional[dict] = None) -> argparse.ArgumentParser:
    cfg = cfg or {}
    p = argparse.ArgumentParser(prog="remember", description="Offline persistent memory for local LLMs.")
    p.add_argument("--db", default=cfg.get("db"), help=f"database path (default: $REMEMBER_DB or {default_db_path()})")
    p.add_argument("-n", "--namespace", default=os.environ.get("REMEMBER_NAMESPACE") or cfg.get("namespace", "default"),
                   help="memory namespace, e.g. a user or agent name (default: default)")
    p.add_argument("--base-url", default=os.environ.get("REMEMBER_BASE_URL") or cfg.get("base_url"),
                   help="local model server: ollama | lmstudio | llamacpp | http://host:port/v1")
    p.add_argument("--embed-model", default=os.environ.get("REMEMBER_EMBED_MODEL") or cfg.get("embed_model"),
                   help="embedding model for semantic search (optional)")
    p.add_argument("--extract-model", default=os.environ.get("REMEMBER_EXTRACT_MODEL") or cfg.get("extract_model"),
                   help="model used to extract facts automatically (optional)")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument("--log-level", choices=["debug", "info", "warning", "error"],
                   help="logging verbosity (default: info for serve, warning otherwise)")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="store a memory"); a.add_argument("content")
    a.add_argument("--kind", default="fact", choices=["fact", "preference", "event", "note"])
    a.add_argument("--importance", type=float, default=0.5)
    a.add_argument("--allow-secrets", action="store_true", help="store even if it looks like a password/key")
    a.add_argument("--ttl-days", type=float, help="forget this automatically after N days")
    s = sub.add_parser("search", help="find relevant memories"); s.add_argument("query")
    s.add_argument("-k", "--limit", type=int, default=5)
    s.add_argument("--kind", choices=["fact", "preference", "event", "note"])
    s.add_argument("--all", action="store_true", help="search every namespace")
    sub.add_parser("recall", help="print the block that would be injected into a prompt").add_argument("query")
    l = sub.add_parser("list", help="list memories"); l.add_argument("--limit", type=int, default=50)
    l.add_argument("--all", action="store_true", help="every namespace")
    l.add_argument("--kind", choices=["fact", "preference", "event", "note"])
    l.add_argument("--order", choices=["recent", "oldest", "important"], default="recent")
    sub.add_parser("get", help="show one memory with its history").add_argument("id")
    e = sub.add_parser("edit", help="edit a memory"); e.add_argument("id")
    e.add_argument("content", nargs="?"); e.add_argument("--kind"); e.add_argument("--importance", type=float)
    r = sub.add_parser("rm", help="delete memories"); r.add_argument("ids", nargs="+")
    c = sub.add_parser("clear", help="delete every memory in the namespace"); c.add_argument("--yes", action="store_true")
    o = sub.add_parser("observe", help="extract and store facts from text"); o.add_argument("text")
    x = sub.add_parser("export", help="write memories to JSONL (or Markdown with --format md)"); x.add_argument("path")
    x.add_argument("--format", choices=["jsonl", "md"], help="default: md if the path ends in .md, else jsonl")
    i = sub.add_parser("import", help="load memories from JSONL"); i.add_argument("path")
    cs = sub.add_parser("consolidate", help="merge near-duplicate memories")
    cs.add_argument("--dry-run", action="store_true"); cs.add_argument("--threshold", type=float)
    pr = sub.add_parser("prune", help="delete stale, unimportant, never-recalled memories and expired ones")
    pr.add_argument("--older-than-days", type=float, help="age threshold for stale memories")
    pr.add_argument("--max-importance", type=float, default=0.4)
    pr.add_argument("--dry-run", action="store_true")
    sub.add_parser("doctor", help="diagnose setup: database, model server, models")
    sub.add_parser("repair", help="check integrity and rebuild the search index")
    sub.add_parser("backup", help="write a consistent copy of the database").add_argument("path")
    sub.add_parser("mcp", help="run as an MCP server over stdio (for Claude Desktop, Cursor, ...)")
    sub.add_parser("reindex", help="(re)compute embeddings for all memories")
    sub.add_parser("stats", help="counts per namespace")

    v = sub.add_parser("serve", help="run the memory-augmented OpenAI-compatible proxy + REST API")
    v.add_argument("--upstream", default=os.environ.get("REMEMBER_UPSTREAM", "ollama"),
                   help="model server to forward to: ollama | lmstudio | llamacpp | URL (default: ollama)")
    v.add_argument("--host", default="127.0.0.1"); v.add_argument("--port", type=int, default=8765)
    v.add_argument("--extract", default="auto", choices=["auto", "llm", "heuristic", "off"])
    v.add_argument("--recall-limit", type=int, default=5)
    v.add_argument("--api-key", default=os.environ.get("REMEMBER_API_KEY") or cfg.get("api_key"),
                   help="require this key (Authorization: Bearer / X-Remember-Key); strongly advised with --host 0.0.0.0")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    try:
        cfg = load_config()
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args = build_parser(cfg).parse_args(argv)
    level = getattr(logging, args.log_level.upper()) if args.log_level else (
        logging.INFO if args.cmd == "serve" else logging.WARNING)
    logging.basicConfig(level=level, format="%(asctime)s %(name)s %(message)s", force=True)
    if args.cmd == "serve" and not args.base_url:
        args.base_url = args.upstream           # one flag is enough for the common case
    llm = LLMClient(args.base_url) if args.base_url else None
    mode = args.extract if args.cmd == "serve" else ("auto" if llm else "heuristic")
    mem = Memory(args.db, namespace=args.namespace, llm=llm, embed_model=args.embed_model,
                 extract_model=args.extract_model, extract=mode)
    try:
        return _run(args, mem)
    except AmbiguousId as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except (ValueError, OSError) as e:      # includes SecretDetected
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        mem.close()


def _run(args: argparse.Namespace, mem: Memory) -> int:
    j = args.json
    if args.cmd == "add":
        _print_items([mem.add(args.content, kind=args.kind, importance=args.importance, source="cli",
                                ttl_days=args.ttl_days, allow_secrets=args.allow_secrets).to_dict()], j)
    elif args.cmd == "search":
        _print_items([r.to_dict() for r in mem.search(args.query, limit=args.limit, kind=args.kind,
                                                      namespace="*" if args.all else None)], j)
    elif args.cmd == "recall":
        print(mem.recall(args.query) or "(nothing relevant)")
    elif args.cmd == "list":
        _print_items([m.to_dict() for m in mem.list(namespace="*" if args.all else None, kind=args.kind,
                                                    limit=args.limit, order=args.order)], j)
    elif args.cmd == "get":
        it = mem.get(args.id)
        if not it:
            print("not found", file=sys.stderr); return 1
        _print_items([it.to_dict()], j)
        if not j:
            for h in mem.store.history(it.id):
                print(f"    {_fmt_time(h['ts'])} {h['event']}: {h['old'] or ''} -> {h['new'] or ''}")
    elif args.cmd == "edit":
        if args.content is None and args.kind is None and args.importance is None:
            print("nothing to change", file=sys.stderr); return 1
        it = mem.update(args.id, content=args.content, kind=args.kind, importance=args.importance)
        if not it:
            print("not found", file=sys.stderr); return 1
        _print_items([it.to_dict()], j)
    elif args.cmd == "rm":
        rc = 0
        for mid in args.ids:
            ok = mem.delete(mid)
            print(f"{'deleted' if ok else 'not found'}: {mid}")
            rc |= 0 if ok else 1
        return rc
    elif args.cmd == "clear":
        if not args.yes:
            print(f"refusing: this deletes all memories in namespace '{mem.namespace}'. Re-run with --yes.", file=sys.stderr)
            return 1
        print(f"deleted {mem.clear(mem.namespace)} memories")
    elif args.cmd == "observe":
        evs = mem.observe(args.text, source="cli")
        if j:
            print(json.dumps(evs, indent=2, ensure_ascii=False))
        else:
            print("\n".join(f"{e['action']}: {e['memory']['content']}" for e in evs) or "(nothing worth remembering)")
    elif args.cmd == "export":
        scope = mem.namespace if args.namespace != "default" else None
        fmt = args.format or ("md" if args.path.lower().endswith(".md") else "jsonl")
        n = mem.export_markdown(args.path, scope) if fmt == "md" else mem.export_jsonl(args.path, scope)
        print(f"exported {n} memories ({fmt})")
    elif args.cmd == "import":
        print(f"imported {mem.import_jsonl(args.path)} memories")
    elif args.cmd == "consolidate":
        res = mem.consolidate(dry_run=args.dry_run, threshold=args.threshold)
        for r in res:
            print(f"{'would merge' if args.dry_run else 'merged'}: '{r['removed']['content']}' -> '{r['kept']['content']}'")
        print(f"{len(res)} duplicate(s) {'found' if args.dry_run else 'merged'}")
    elif args.cmd == "prune":
        n_exp = 0 if args.dry_run else mem.purge_expired()
        victims = mem.prune(older_than_days=args.older_than_days, max_importance=args.max_importance,
                            dry_run=args.dry_run) if args.older_than_days is not None else []
        for m in victims:
            print(f"{'would delete' if args.dry_run else 'deleted'}: {m.id}  {m.content}")
        print(f"{len(victims)} stale, {n_exp} expired")
    elif args.cmd == "doctor":
        return _doctor(mem)
    elif args.cmd == "repair":
        before = mem.check()
        left = mem.repair()
        print("problems found: " + ("; ".join(before) if before else "none") + "\nindex rebuilt; " +
              ("still failing: " + "; ".join(left) if left else "database healthy"))
        return 1 if left else 0
    elif args.cmd == "backup":
        mem.backup(args.path)
        print(f"backed up to {args.path}")
    elif args.cmd == "mcp":
        from .mcp import McpServer
        McpServer(mem).run()
    elif args.cmd == "reindex":
        print(f"embedded {mem.reindex()} memories")
    elif args.cmd == "stats":
        st = mem.stats()
        if j:
            print(json.dumps(st, indent=2))
        else:
            print(f"db: {mem.store.path}  ({st['db_bytes'] / 1024:.0f} KiB)")
            print(f"memories: {st['total']}  (embedded: {st['with_embeddings']}, expiring: {st['with_expiry']})")
            print("by kind:      " + (", ".join(f"{k}={v}" for k, v in st["by_kind"].items()) or "-"))
            print("by namespace: " + (", ".join(f"{k}={v}" for k, v in st["by_namespace"].items()) or "-"))
            print(f"oldest: {_fmt_time(st['oldest'])}   newest: {_fmt_time(st['newest'])}")
    elif args.cmd == "serve":
        from .server import serve
        srv = serve(mem, args.upstream, args.host, args.port, recall_limit=args.recall_limit,
                    api_key=args.api_key)
        if args.host not in ("127.0.0.1", "localhost", "::1") and not args.api_key:
            print("warning: listening beyond localhost without --api-key; anyone on the network can read your memories",
                  file=sys.stderr)
        print(f"remember proxy on http://{args.host}:{args.port}/v1  ->  {srv.upstream.geturl()}\n"
              f"memories: {mem.store.path}  (Ctrl+C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
    return 0


def _doctor(mem: Memory) -> int:
    import sqlite3
    ok = True

    def line(good: bool, msg: str) -> None:
        nonlocal ok
        ok &= good
        print(("ok   " if good else "FAIL ") + msg)

    line(True, f"sqlite {sqlite3.sqlite_version} with FTS5, database {mem.store.path}")
    problems = mem.check()
    line(not problems, "database integrity" + (": " + "; ".join(problems) if problems else ""))
    line(True, f"{mem.store.count()} memories in namespace-wide total")
    if mem.llm is None:
        print("info no model server configured (--base-url); keyword search and rule-based extraction only")
        return 0 if ok else 1
    try:
        models = mem.llm.list_models()
        line(True, f"model server {mem.llm.base_url} reachable, {len(models)} model(s)")
        for label, name in (("extract model", mem.extract_model), ("embed model", mem.embed_model)):
            if name:
                found = any(m == name or m.split(":")[0] == name.split(":")[0] for m in models)
                line(found, f"{label} '{name}' " + ("available" if found else f"not listed; have: {', '.join(models[:8])}"))
    except Exception as e:  # noqa: BLE001 - report anything
        line(False, f"model server unreachable: {e}")
        return 1
    if mem.embed_model:
        try:
            dim = len(mem.llm.embed(["ping"], mem.embed_model)[0])
            line(True, f"embeddings work ({dim} dimensions)")
        except Exception as e:  # noqa: BLE001
            line(False, f"embedding call failed: {e}")
    return 0 if ok else 1



if __name__ == "__main__":
    raise SystemExit(main())
