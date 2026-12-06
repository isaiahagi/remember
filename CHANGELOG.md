# Changelog

## 0.2.0

Added
- MCP stdio server (`remember mcp`) with search, recall, add, update, delete and list tools.
- Memory expiry (`--ttl-days`), `prune`, `consolidate`, `backup`, `repair`, `doctor` commands.
- Optional API key for the proxy and REST API; request body size limit (413).
- Ollama-native `/api/chat` support in the proxy.
- Secret guard: passwords, keys, tokens, card numbers and SSNs are not memorised.
- Recall uses the previous user turn when the latest message is a short follow-up.
- More rule-based extraction patterns (birthday, family/pets, diet, languages, learning, tools).
- JSON config file, `--log-level`, Markdown export, `--kind`/`--all`/`--order` filters, `Memory.stats()`.
- Versioned schema migrations (database upgrades itself; newer databases are refused rather than damaged).
- Dockerfile (not built in CI), benchmark script, integrations guide, CONTRIBUTING.
- Tests: concurrency, retrieval quality, MCP, safety, config.

Changed
- Health endpoint no longer reports memory counts (it is unauthenticated).

## 0.1.0

Initial MVP: SQLite + FTS5 store, hybrid search, LLM and rule-based extraction, OpenAI-compatible proxy, REST API, CLI.
