"""Optional JSON config file so you don't repeat flags.

Location: $REMEMBER_CONFIG, else <home>/config.json where home is $REMEMBER_HOME or ~/.remember.
Precedence: command-line flag > environment variable > config file > built-in default.

    {"base_url": "ollama", "extract_model": "llama3.2:3b", "embed_model": "nomic-embed-text",
     "namespace": "me", "db": "D:/memories/memory.db"}
"""
from __future__ import annotations

import json
import os
from typing import Any

KEYS = {"base_url", "embed_model", "extract_model", "namespace", "db", "api_key"}


def config_path() -> str:
    if os.environ.get("REMEMBER_CONFIG"):
        return os.environ["REMEMBER_CONFIG"]
    home = os.environ.get("REMEMBER_HOME") or os.path.join(os.path.expanduser("~"), ".remember")
    return os.path.join(home, "config.json")


def load_config(path: str | None = None) -> dict[str, Any]:
    """Return the config dict ({} if the file does not exist). Raises ValueError on a malformed file."""
    path = path or config_path()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise ValueError(f"cannot read config {path}: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must be a JSON object")
    unknown = set(data) - KEYS
    if unknown:
        raise ValueError(f"config {path}: unknown key(s) {sorted(unknown)}; allowed: {sorted(KEYS)}")
    return data
