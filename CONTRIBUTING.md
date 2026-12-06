# Contributing

Thanks for helping. The project goals: offline, tiny, dependency-free, useful.

## Setup

```
git clone https://github.com/isaiahagi/remember && cd remember
pip install -e ".[dev]"
pytest
```

## Ground rules

- **No runtime dependencies.** Standard library only. Optional accelerators (numpy) must degrade gracefully.
- **Offline by default.** Nothing may call the network except the model server the user configured.
- **Every behaviour change needs a test.** Tests use a fake model server (`tests/conftest.py`), so they run without Ollama.
- Keep commits small and focused; explain *why* in the message.
- Memories are user data: never add telemetry, and never make destructive operations default (`clear` needs `--yes`).

## Where things live

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Storage is `store.py`, logic is `engine.py`, HTTP is `server.py`.
