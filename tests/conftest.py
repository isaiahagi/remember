import hashlib
import re

import pytest

from remember import Memory
from remember.llm import LLMError


class FakeLLM:
    """Stands in for a local model server: hashed bag-of-words embeddings + scripted chat replies."""

    def __init__(self, reply: str = '{"memories":[],"forget":[]}', fail: bool = False):
        self.reply, self.fail = reply, fail
        self.chat_calls: list[list[dict]] = []
        self.embed_calls = 0

    def chat(self, messages, model, temperature=0.0, max_tokens=512):
        self.chat_calls.append(messages)
        if self.fail:
            raise LLMError("down")
        return self.reply

    def embed(self, texts, model):
        self.embed_calls += 1
        if self.fail:
            raise LLMError("down")
        out = []
        for t in texts:
            v = [0.0] * 64
            for w in re.findall(r"\w+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1.0
            out.append(v)
        return out


@pytest.fixture
def mem(tmp_path):
    m = Memory(str(tmp_path / "m.db"))
    yield m
    m.close()


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture(autouse=True)
def _isolate_user_config(tmp_path, monkeypatch):
    """Never let a developer's real ~/.remember or REMEMBER_* env leak into tests."""
    for k in ("REMEMBER_DB", "REMEMBER_NAMESPACE", "REMEMBER_BASE_URL", "REMEMBER_EMBED_MODEL",
              "REMEMBER_EXTRACT_MODEL", "REMEMBER_API_KEY", "REMEMBER_UPSTREAM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("REMEMBER_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("REMEMBER_CONFIG", str(tmp_path / "no-config.json"))
