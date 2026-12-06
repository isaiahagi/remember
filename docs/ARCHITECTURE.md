# Architecture

## Landscape and what we chose

| Project | Approach | Why not just use it |
|---|---|---|
| Mem0 | LLM fact extraction + vector store | Cloud-first defaults; needs a vector DB and embeddings for anything to work |
| Letta (MemGPT) | Full agent runtime with tiered memory | You adopt its runtime instead of adding memory to yours |
| Zep / Graphiti | Temporal knowledge graph | Heavy infrastructure (graph DB) |
| Small SQLite projects | Local, vector-first | Most require an embedding model before search works at all |

`remember` takes the useful ideas (LLM-driven fact extraction that can *update* old facts, hybrid retrieval)
and drops the infrastructure. Design constraints: stdlib-only, one file on disk, works with zero models loaded,
and integrates without code changes through the OpenAI-compatible API that all three target runtimes expose.

(Comparison based on public descriptions as of late 2026, not on benchmarks we ran.)

## Modules (`src/remember/`)

| Module | Responsibility |
|---|---|
| `store.py` | SQLite schema, FTS5 index kept in sync by triggers, CRUD, history, id-prefix lookup. Thread-safe via one lock. |
| `engine.py` | `Memory`: add (with dedupe), search (hybrid + boosts), recall (prompt block), observe (extract + apply), import/export, reindex. |
| `extract.py` | LLM extraction prompt, tolerant JSON parser, regex fallback with "slots" (attributes that get overwritten). |
| `llm.py` | Tiny OpenAI-compatible client (`/chat/completions`, `/embeddings`) over urllib. Presets for the three runtimes. |
| `vectors.py` | float32 packing (unit-normalised), cosine top-k; numpy used when present. |
| `server.py` | Threaded HTTP server: memory-augmented proxy, REST API. Extraction runs on a single background worker. |
| `cli.py` | argparse front end over the above. |

## Data model

`memories(id, namespace, content, kind, importance, source, created_at, updated_at, last_accessed, access_count,
embedding, embed_model)` plus `memories_fts` (external-content FTS5, porter stemmer) and `history` (add/update/delete log).

- `namespace` separates users or agents. All models share a namespace by default; that is what makes memory cross-model.
- `source` records which model or app wrote the memory.
- Vectors store `embed_model`; changing the embedding model never mixes vector spaces. `remember reindex` re-embeds.
- Editing content clears the stale vector, which is recomputed immediately if embeddings are enabled.

## Retrieval

1. Query is reduced to non-stopword terms and run as an OR query, ranked by BM25. Results scoring below 25% of the
   best are dropped (kills single-common-word matches).
2. If embeddings are on: cosine top-50 over the namespace, minimum similarity 0.3.
3. Reciprocal-rank fusion (k=60) merges both lists.
4. Score is multiplied by `(0.75 + 0.5*importance)` and a mild recency factor (`1 + 0.1*exp(-age/60d)`).
5. `recall()` formats the top results under a character budget and pads with high-importance memories (>=0.8)
   when few matches exist, so names and allergies are not lost to a vague query.

## Write path (`observe`)

```
user text -> related = search(text) + 5 most recent
          -> LLM (if configured) returns {memories:[{text, kind, importance, replaces}], forget:[ids]}
             else / on failure: regex rules
          -> apply: forget -> delete; replaces/slot -> update in place; otherwise add with dedupe
```

IDs the model returns are validated against the ids it was shown and the namespace, so a hallucinated or
cross-namespace id cannot delete or overwrite anything.

## Extension points

- New runtime: anything speaking the OpenAI API works via `--base-url`.
- New extractor: build an `Extraction` and call `Memory._apply`, or subclass `Memory.observe`.
- Different storage: `Memory` only touches `Store`; swap it for another implementation of the same methods.
