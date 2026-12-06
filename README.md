# remember

Persistent, offline memory for local LLMs and agents. One SQLite file, no cloud, no API keys, no dependencies.

Anything that talks to Ollama, LM Studio or llama.cpp can get long-term memory that survives restarts and
**carries across models**: tell `llama3.2` your name today, and `gemma3` knows it tomorrow.

```
 your app / chat UI ──►  remember proxy  ──►  Ollama / LM Studio / llama.cpp
                          │   ▲
          recall ◄────────┘   └──── extract facts in the background
                          ▼
                  ~/.remember/memory.db   (SQLite + FTS5, optional vectors)
```

## Install

```powershell
pip install git+https://github.com/isaiahagi/remember
```

Requires Python 3.9+. Zero runtime dependencies (`pip install numpy` is optional and speeds up vector search).

## Quick start: the proxy (no code changes)

```powershell
remember serve --upstream ollama          # or lmstudio, llamacpp, http://host:port/v1
```

Point your client at `http://127.0.0.1:8765/v1` instead of the model server. Every request to
`/v1/chat/completions` now gets relevant memories injected into the system prompt, and durable facts from
the user's message are saved in the background. Streaming works. All other `/v1/*` routes pass straight through.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
client.chat.completions.create(model="llama3.2:3b",
    messages=[{"role": "user", "content": "I'm Ada, I live in London and I love rock climbing."}])
# ...days later, with a different model:
client.chat.completions.create(model="gemma3:4b",
    messages=[{"role": "user", "content": "Suggest a weekend plan for me."}])
```

Per-request controls: `X-Remember-Namespace: alice` (or the OpenAI `user` field) keeps people separate;
`X-Remember-Disable: 1` skips recall and learning for that request.

## Python API

```python
from remember import Memory, LLMClient

mem = Memory(namespace="alice",
             llm=LLMClient("ollama"),          # optional: enables LLM extraction / embeddings
             extract_model="llama3.2:3b")

mem.add("The user is allergic to peanuts", importance=0.95)
mem.observe("Hi, I'm Ada and I just moved to Berlin")      # extract + store facts automatically
mem.search("what can't she eat?")                          # -> [SearchResult(memory, score)]
system_prompt += "\n\n" + mem.recall("plan dinner")        # ready-to-inject block ('' if nothing relevant)

mem.update(item_id, content="The user is allergic to tree nuts")
mem.delete(item_id)
```

See [examples/chat.py](examples/chat.py) for a complete chat loop (`python examples/chat.py --model llama3.2:3b`).

## CLI: manage what the model remembers

```powershell
remember list                      remember search "peanuts"
remember add "Prefers metric units" --kind preference
remember get 5970d9               # full record + edit history (id prefixes work)
remember edit 5970d9 "The user is building a Roblox obby"
remember rm 5970d9 fb45da
remember export backup.jsonl      remember import backup.jsonl
remember clear --yes              remember stats
```

Keeping it healthy:

```powershell
remember consolidate --dry-run     # merge near-duplicates
remember prune --older-than-days 90   # drop old, unimportant, never-recalled memories (and expired ones)
remember add "Dentist Friday" --ttl-days 7   # memories can expire on their own
remember backup memory-backup.db   remember repair   remember doctor
remember export notes.md           # human-readable dump (use .jsonl to round-trip)
```

Global flags: `--db`, `-n/--namespace`, `--base-url`, `--embed-model`, `--extract-model`, `--json`, `--log-level`.
Env: `REMEMBER_DB`, `REMEMBER_HOME`, `REMEMBER_NAMESPACE`, `REMEMBER_BASE_URL`, `REMEMBER_EMBED_MODEL`,
`REMEMBER_EXTRACT_MODEL`, `REMEMBER_API_KEY`. Or put the same settings in `~/.remember/config.json`
(flag > env > config; see [config.py](src/remember/config.py)).

REST API on the same server: `GET/POST /memories`, `GET/PATCH/DELETE /memories/{id}`, `POST /search`, `GET /health`.
Use `remember serve --api-key ...` to require a key on everything except `/health`.

**MCP**: `remember mcp` runs a stdio MCP server (search, recall, add, update, delete, list) for Claude Desktop,
Cursor and similar. See [docs/INTEGRATIONS.md](docs/INTEGRATIONS.md) for runtimes, front ends and code samples.

## How it works

- **Storage**: one SQLite file (WAL mode). Full-text index via FTS5 with BM25 and stemming; an edit/delete history table.
- **Retrieval**: BM25 keyword search by default, which needs no model at all. Add `--embed-model nomic-embed-text`
  (any OpenAI-compatible embedding model) for hybrid search: keyword and vector ranks are fused with
  reciprocal-rank fusion, then nudged by importance and recency.
- **Automatic storage**: if a model is available, it extracts third-person facts as JSON. It is shown related and
  recent memories, so "I moved to Berlin" **replaces** "lives in Paris" instead of contradicting it, and "forget X" works.
  If the model is down or returns garbage, simple regex rules still catch names, locations, jobs, preferences,
  allergies and "remember that ...".
- **De-duplication**: identical or near-identical memories merge rather than pile up.
- **Footprint**: no resident model, no background loops. Memory use is a SQLite connection; vector search loads
  only the embeddings of the namespace being queried. On the author's Windows desktop (`benchmarks/bench.py`,
  20,000 memories): search p50 2.4 ms, `recall` p50 1.8 ms, 4.6 MB on disk; cosine top-50 over 20,000 768-dim
  vectors 37 ms with numpy. Your numbers will vary.

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Privacy and safety

- Nothing leaves your machine except requests to the model server you configure. The proxy binds to `127.0.0.1`.
- Authentication is off by default (localhost only). If you bind beyond localhost, set `--api-key`; the CLI warns if you don't.
- Passwords, API keys, tokens, card numbers and SSNs are refused (automatic extraction skips them; `add` needs
  `--allow-secrets`). It's a best-effort pattern guard, not a guarantee. The database itself is **not encrypted**.
- Memories are injected into the system prompt as notes. A malicious message the user pastes could try to plant a
  memory that steers later chats; review with `remember list` and delete anything unwanted.

## Limitations (v0.1)

- Extraction quality depends on your local model; 3B models miss things and occasionally invent. Tune with `--extract-model`.
- Only the user's message is mined for facts, not assistant replies or tool output.
- Vector search is brute-force cosine: measured ~15 ms for 2,000 × 768-dim vectors in pure Python (extrapolates to ~0.4 s at 50k; numpy is much faster). Keyword search over 20k memories took ~1 ms. Not designed for millions.
- Consolidation is lexical (word overlap), not semantic; it merges near-identical wording, not paraphrases.
- Keyword-only retrieval misses pure paraphrases (measured recall@3 = 0.80 on our small labelled set in
  `tests/test_retrieval_quality.py`); add an embedding model to cover them. The embedding path has only been tested with a fake server.
- Not verified against LM Studio, llama.cpp or specific front ends yet; see the status column in the integrations guide.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

MIT licensed.
