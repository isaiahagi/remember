"""Minimal OpenAI-compatible client. Ollama, LM Studio and llama.cpp all expose /v1."""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Optional

PRESETS = {
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
    "llamacpp": "http://localhost:8080/v1",
}


def resolve_base_url(value: str) -> str:
    return PRESETS.get(value.lower(), value).rstrip("/")


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url: str = "ollama", api_key: Optional[str] = None, timeout: float = 120.0):
        self.base_url = resolve_base_url(base_url)
        self.api_key = api_key
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            self.base_url + path, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise LLMError(f"{self.base_url}{path}: {e}") from e

    def list_models(self) -> list[str]:
        req = urllib.request.Request(self.base_url + "/models",
                                     headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout, 10)) as r:
                data = json.loads(r.read())
            return [m["id"] for m in data.get("data", [])]
        except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError) as e:
            raise LLMError(f"{self.base_url}/models: {e}") from e

    def chat(self, messages: list[dict[str, Any]], model: str, temperature: float = 0.0,
             max_tokens: int = 512) -> str:
        data = self._post("/chat/completions", {"model": model, "messages": messages, "stream": False,
                                                "temperature": temperature, "max_tokens": max_tokens})
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected chat response: {str(data)[:200]}") from e
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    def embed(self, texts: list[str], model: str) -> list[list[float]]:
        data = self._post("/embeddings", {"model": model, "input": texts})
        try:
            rows = sorted(data["data"], key=lambda d: d.get("index", 0))
            return [r["embedding"] for r in rows]
        except (KeyError, TypeError) as e:
            raise LLMError(f"unexpected embeddings response: {str(data)[:200]}") from e
