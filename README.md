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

Global flags: `--db`, `-n/--namespace`, `--base-url`, `--embed-model`, `--extract-model`, `--json`.
Env: `REMEMBER_DB`, `REMEMBER_HOME`, `REMEMBER_NAMESPACE`, `REMEMBER_BASE_URL`, `REMEMBER_EMBED_MODEL`, `REMEMBER_EXTRACT_MODEL`.

REST API on the same server: `GET/POST /memories`, `GET/PATCH/DELETE /memories/{id}`, `POST /search`, `GET /health`.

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
  only the embeddings of the namespace being queried.

More detail in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Privacy and safety

- Nothing leaves your machine except requests to the model server you configure. The proxy binds to `127.0.0.1`.
- The proxy has **no authentication**. Don't bind it to `0.0.0.0` on an untrusted network.
- Memories are injected into the system prompt as notes. A malicious message the user pastes could try to plant a
  memory that steers later chats; review with `remember list` and delete anything unwanted.

## Limitations (v0.1)

- Extraction quality depends on your local model; 3B models miss things and occasionally invent. Tune with `--extract-model`.
- Only the user's message is mined for facts, not assistant replies or tool output.
- Vector search is brute-force cosine: measured ~15 ms for 2,000 × 768-dim vectors in pure Python (extrapolates to ~0.4 s at 50k; numpy is much faster). Keyword search over 20k memories took ~1 ms. Not designed for millions.
- No memory expiry/consolidation yet; use `remember list --all` and `rm`.

## Development

```powershell
pip install -e ".[dev]"
pytest
```

MIT licensed.
