# Integrations

Three ways in, from least to most code:

1. **Proxy**: run `remember serve`, point your app's base URL at it. No code changes.
2. **MCP**: `remember mcp` for apps that speak the Model Context Protocol; the model decides when to save/search.
3. **Python API**: `from remember import Memory` inside your own agent loop.

Status key: **verified** = exercised against a real server on the author's machine; **expected** = follows from the
protocol and is covered by tests with a fake server, but not tried against the real app. Please report mismatches.

## Model runtimes (proxy)

| Runtime | Command | Status |
|---|---|---|
| Ollama (OpenAI-compatible `/v1`) | `remember serve --upstream ollama` | verified (llama3.2:3b, gemma3:4b) |
| Ollama native `/api/chat` | same command; point the client at `http://127.0.0.1:8765` | expected |
| LM Studio | start its local server, `remember serve --upstream lmstudio` | expected |
| llama.cpp `llama-server` | `remember serve --upstream llamacpp` (port 8080) | expected |
| Anything else OpenAI-compatible | `remember serve --upstream http://host:port/v1` | expected |

The proxy listens on `127.0.0.1:8765`. Use `--port` to change it. Chat requests get memories injected; everything
else is forwarded unchanged.

## Chat front ends

Point the OpenAI-compatible base URL at `http://127.0.0.1:8765/v1` (any API key string).

- **Open WebUI**: Settings, Connections, add an OpenAI connection with that URL. To go through the Ollama
  connection instead, set `OLLAMA_BASE_URL=http://127.0.0.1:8765`. (expected)
- **Continue / Cline / other editor assistants**: set the provider's `apiBase` / base URL to the proxy. (expected)
- **SillyTavern**: Chat Completion, Custom (OpenAI-compatible), URL as above. (expected)

Give each person their own memory with the header `X-Remember-Namespace: name`, or the OpenAI `user` field.
If your front end cannot add headers, run one proxy per person on different ports with different `REMEMBER_NAMESPACE`.

## Libraries

```python
# openai SDK
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")

# LangChain
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local", model="llama3.2:3b")
```

## MCP (Claude Desktop, Cursor, LM Studio, ...)

```json
{ "mcpServers": { "remember": { "command": "remember", "args": ["mcp"] } } }
```

Set `REMEMBER_DB` in the `env` block to share one database with the proxy. With MCP the model chooses when to call
`remember_search` / `remember_add`, so this suits capable models; small local models do better with the proxy,
which recalls and learns automatically on every turn.

## Custom agent loop

```python
from remember import Memory, LLMClient

mem = Memory(namespace="agent-1", llm=LLMClient("ollama"), extract_model="llama3.2:3b")

def step(user_text, history):
    system = "You are a helpful agent.\n\n" + mem.recall(user_text)
    reply = my_model(system, history + [user_text])
    mem.observe(user_text, source="my-agent")
    return reply
```

## Sharing a database

Several apps may open the same database file at once (SQLite WAL mode; covered by `tests/test_concurrency.py`).
Keep it on a local disk, not a network share.
