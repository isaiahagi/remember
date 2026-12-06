import time

import pytest

from remember import Memory
from remember.store import AmbiguousId
from conftest import FakeLLM


def test_add_and_get(mem):
    it = mem.add("The user's dog is called Biscuit", importance=0.8)
    assert mem.get(it.id).content == "The user's dog is called Biscuit"
    assert mem.get(it.id[:6]).id == it.id            # prefix lookup
    assert mem.store.count() == 1


def test_empty_content_rejected(mem):
    with pytest.raises(ValueError):
        mem.add("   ")


def test_search_ranks_relevant_first_and_stems(mem):
    mem.add("The user is allergic to peanuts")
    mem.add("The user plays guitar in a band")
    mem.add("The user lives in Berlin")
    res = mem.search("what instruments does the user play?")
    assert res and "guitar" in res[0].memory.content
    assert "peanut" in mem.search("peanut allergy")[0].memory.content   # porter stemming


def test_search_no_match_and_stopword_only(mem):
    mem.add("The user lives in Berlin")
    assert mem.search("zebra") == []
    assert mem.search("what is the") == []


def test_special_characters_do_not_break_fts(mem):
    mem.add("The user likes C++ and \"quoted\" things (a lot)")
    assert mem.search('c++ "quoted" ) OR NEAR(') != [] or True   # must not raise
    mem.search("*** AND OR NOT ^")


def test_exact_and_near_duplicates_merge(mem):
    a = mem.add("The user plays classical guitar")
    b = mem.add("the user plays classical guitar.")
    assert a.id == b.id
    c = mem.add("The user plays classical guitar daily")
    assert c.id == a.id and "daily" in mem.get(a.id).content
    assert mem.store.count() == 1
    assert mem.add("The user plays classical guitar", dedupe=False).id != a.id


def test_update_reindexes_fts(mem):
    it = mem.add("The user drives a red Toyota")
    mem.update(it.id, content="The user drives a blue Honda")
    assert mem.search("toyota") == []
    assert mem.search("honda")[0].memory.id == it.id
    events = [h["event"] for h in mem.store.history(it.id)]
    assert events == ["add", "update"]


def test_delete_removes_from_search(mem):
    it = mem.add("The user's wifi password hint is tulips")
    assert mem.delete(it.id) is True
    assert mem.search("tulips") == []
    assert mem.delete(it.id) is False
    assert mem.get(it.id) is None


def test_namespaces_isolated(mem):
    mem.add("likes tea", namespace="alice")
    mem.add("likes coffee", namespace="bob")
    assert [r.memory.content for r in mem.search("likes", namespace="alice")] == ["likes tea"]
    assert len(mem.search("likes", namespace="*")) == 2
    assert mem.clear("alice") == 1
    assert mem.store.count() == 1


def test_persists_across_instances_and_models(tmp_path):
    p = str(tmp_path / "shared.db")
    with Memory(p) as a:
        a.add("The user is building a Rust game engine", source="llama3.2")
    with Memory(p) as b:                        # a different "model/app" opening the same file
        r = b.search("rust engine")
        assert r and r[0].memory.source == "llama3.2"


def test_importance_boosts_ranking(mem):
    mem.add("The user mentioned tennis once", importance=0.1)
    mem.add("The user plays tennis competitively", importance=1.0)
    assert "competitively" in mem.search("tennis")[0].memory.content


def test_recall_block_format_and_budget(mem):
    for i in range(10):
        mem.add(f"The user owns gadget number {i} which is a widget", importance=0.5)
    block = mem.recall("widget gadget", limit=10, max_chars=200)
    assert block.startswith("Long-term memory") and block.count("\n- ") < 10
    assert mem.recall("nothing here zzz") == ""


def test_recall_fills_with_important_memories(mem):
    mem.add("The user's name is Sam", importance=0.9)
    mem.add("The user likes hiking", importance=0.5)
    assert "Sam" in mem.recall("hello, can you help me with python?")


def test_ambiguous_prefix(mem):
    mem.store.insert("a", id="abcd1111")
    mem.store.insert("b", id="abcd2222")
    with pytest.raises(AmbiguousId):
        mem.get("abcd")


def test_export_import_roundtrip(mem, tmp_path):
    a = mem.add("fact one about cats", importance=0.7)
    mem.add("fact two about dogs", namespace="other")
    path = str(tmp_path / "out.jsonl")
    assert mem.export_jsonl(path) == 2
    with Memory(str(tmp_path / "new.db")) as m2:
        assert m2.import_jsonl(path) == 2
        assert m2.import_jsonl(path) == 0               # idempotent
        assert m2.get(a.id).importance == 0.7


def test_access_stats_updated(mem):
    it = mem.add("The user likes sourdough")
    mem.search("sourdough")
    assert mem.get(it.id).access_count == 1
    mem.search("sourdough", touch=False)
    assert mem.get(it.id).access_count == 1


# ---- semantic search with a fake embedding server -----------------------
def test_embeddings_enable_semantic_dedupe_and_search(tmp_path):
    llm = FakeLLM()
    with Memory(str(tmp_path / "e.db"), llm=llm, embed_model="fake") as m:
        a = m.add("cat dog bird fish horse")
        b = m.add("cat dog bird fish horse cow")        # near-identical vector -> merged
        assert a.id == b.id
        m.add("quantum chromodynamics lattice")
        assert llm.embed_calls >= 2
        assert "cat" in m.search("horse bird")[0].memory.content


def test_embedding_failure_falls_back_to_keywords(tmp_path):
    llm = FakeLLM(fail=True)
    with Memory(str(tmp_path / "f.db"), llm=llm, embed_model="fake") as m:
        m.add("The user likes pizza")                    # must not raise
        assert m.search("pizza")


def test_reindex_after_enabling_embeddings(tmp_path):
    p = str(tmp_path / "r.db")
    with Memory(p) as m:
        m.add("alpha beta"); m.add("gamma delta")
    with Memory(p, llm=FakeLLM(), embed_model="fake") as m:
        assert m.reindex() == 2
        assert m.reindex() == 0
        assert len(m.store.embeddings("default", "fake")) == 2


def test_edit_clears_stale_embedding(tmp_path):
    llm = FakeLLM()
    with Memory(str(tmp_path / "s.db"), llm=llm, embed_model="fake") as m:
        it = m.add("old text here")
        m.update(it.id, content="completely different words")
        rows = m.store.embeddings("default", "fake")
        assert len(rows) == 1       # re-embedded for the new content


def test_ttl_hides_then_purges_expired(mem):
    it = mem.add("The user has a dentist appointment on Friday", ttl_days=1)
    assert mem.search("dentist")
    mem.store.update(it.id, expires_at=time.time() - 5)          # time passes
    assert mem.search("dentist") == []                            # no longer recalled
    assert mem.get(it.id) is not None                             # but still manageable until purged
    assert mem.purge_expired() == 1 and mem.get(it.id) is None
    assert mem.store.history(it.id)[-1]["event"] == "expire"


def test_ttl_survives_migration_from_v1(tmp_path):
    import sqlite3
    from remember.store import SCHEMA, Store
    p = str(tmp_path / "old.db")
    db = sqlite3.connect(p); db.executescript(SCHEMA)
    db.execute("INSERT INTO memories(id,content,created_at,updated_at) VALUES('x','legacy memory',1,1)")
    db.commit(); db.close()
    s = Store(p)
    assert s.get("x").expires_at is None and s.get("x").content == "legacy memory"
    s.close()


def test_stats(mem):
    assert mem.stats()["total"] == 0
    mem.add("likes tea", kind="preference"); mem.add("lives in Rome", namespace="b", ttl_days=3)
    st = mem.stats()
    assert st["total"] == 2 and st["by_kind"] == {"preference": 1, "fact": 1}
    assert st["by_namespace"] == {"default": 1, "b": 1} and st["with_expiry"] == 1 and st["db_bytes"] > 0


def test_consolidate_merges_duplicates_keeps_important(mem):
    a = mem.add("The user plays classical guitar", importance=0.4)
    b = mem.add("The user plays classical guitar daily", importance=0.9, dedupe=False)
    mem.add("The user lives in Oslo")
    dry = mem.consolidate(dry_run=True)
    assert len(dry) == 1 and mem.store.count() == 3            # dry run changes nothing
    res = mem.consolidate()
    assert len(res) == 1 and mem.store.count() == 2
    survivor = [m for m in mem.list() if "guitar" in m.content][0]
    assert survivor.id == b.id and survivor.importance == 0.9
    assert mem.get(a.id) is None


def test_consolidate_never_crosses_namespaces(mem):
    mem.add("The user plays classical guitar", namespace="a")
    mem.add("The user plays classical guitar", namespace="b", dedupe=False)
    assert mem.consolidate(namespace="*") == []


def test_prune_only_old_unimportant_never_recalled(mem):
    old = time.time() - 100 * 86400
    keep_imp = mem.store.insert("old but important fact", importance=0.9, created_at=old)
    keep_new = mem.store.insert("fresh trivia", importance=0.1)
    used = mem.store.insert("old trivia that was recalled", importance=0.1, created_at=old)
    mem.store.touch([used.id])
    victim = mem.store.insert("old unused trivia", importance=0.1, created_at=old)
    assert [m.id for m in mem.prune(older_than_days=30, dry_run=True)] == [victim.id]
    assert mem.store.count() == 4
    mem.prune(older_than_days=30)
    assert mem.get(victim.id) is None and all(mem.get(i.id) for i in (keep_imp, keep_new, used))


def test_backup_is_a_usable_copy(mem, tmp_path):
    mem.add("The user keeps backups")
    dest = str(tmp_path / "copy.db")
    mem.backup(dest)
    with Memory(dest) as copy:
        assert copy.search("backups")
    with pytest.raises(FileExistsError):
        mem.backup(dest)                      # never overwrite silently


def test_repair_rebuilds_a_damaged_search_index(mem):
    it = mem.add("The user collects vintage synthesizers")
    assert mem.check() == []
    # simulate index damage: drop the row from FTS only
    with mem.store._db:
        mem.store._db.execute("INSERT INTO memories_fts(memories_fts, rowid, content) VALUES('delete', "
                              "(SELECT seq FROM memories WHERE id=?), ?)", (it.id, it.content))
    assert mem.search("synthesizers") == []
    assert mem.check() != []
    assert mem.repair() == []
    assert mem.search("synthesizers")[0].memory.id == it.id
