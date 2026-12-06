"""Guards retrieval quality of the keyword (no-model) path with a small labelled corpus.

Measured baseline: recall@3 = 0.80. The misses are pure paraphrases (no shared words), which only the optional
embedding path can fix. If you change tokenising, scoring or fusion, this should not drop.
Queries are phrased the way people actually ask, not copied from the memory text.
"""
import pytest

from remember import Memory

CORPUS = {
    "name": "The user's name is Isaiah.",
    "city": "The user lives in Columbus, Ohio.",
    "job": "The user works as a game developer.",
    "game": "The user is building a Roblox obstacle course game called Skyward.",
    "diet": "The user is allergic to peanuts and avoids shellfish.",
    "pet": "The user's dog is named Biscuit, a golden retriever.",
    "editor": "The user's favorite code editor is Neovim.",
    "os": "The user runs Windows 11 on a Ryzen 7 desktop with 16 GB of RAM.",
    "lang": "The user is learning Rust and already knows Python and Luau.",
    "music": "The user plays bass guitar in a weekend band.",
    "coffee": "The user drinks coffee black, no sugar.",
    "sleep": "The user usually goes to bed around midnight.",
    "units": "The user prefers metric units for measurements.",
    "style": "The user prefers short, direct answers without filler.",
    "gym": "The user lifts weights three times a week.",
    "car": "The user drives a blue Honda Civic.",
    "sister": "The user's sister Maya studies medicine in Chicago.",
    "trip": "The user is planning a trip to Japan next spring.",
    "book": "The user is reading Dune by Frank Herbert.",
    "tea": "The user dislikes green tea.",
    "model": "The user runs local models with Ollama, mainly qwen3 and gemma3.",
    "tz": "The user is in the Eastern time zone.",
    "birthday": "The user's birthday is in October.",
    "wifi": "The user's home network has a mesh router in the hallway.",
    "stream": "The user streams on Twitch on Saturday evenings.",
}

QUERIES = [  # (question, expected corpus key)
    ("what should I call him?", "name"),
    ("which city does he live in", "city"),
    ("what does the user do for work", "job"),
    ("how is the obby project going", "game"),
    ("any food allergies I should avoid in a recipe", "diet"),
    ("how is my dog doing", "pet"),
    ("which editor do I use", "editor"),
    ("how much memory does my computer have", "os"),
    ("what programming languages is the user learning", "lang"),
    ("does the user play any instruments", "music"),
    ("how does the user take coffee", "coffee"),
    ("convert this distance for me", "units"),
    ("keep the answer brief", "style"),
    ("what car does the user drive", "car"),
    ("where is the sister studying", "sister"),
    ("help plan the japan itinerary", "trip"),
    ("what novel is the user reading", "book"),
    ("suggest a drink, not tea", "tea"),
    ("which local models are installed with ollama", "model"),
    ("when does the user stream", "stream"),
]


@pytest.fixture(scope="module")
def loaded(tmp_path_factory):
    m = Memory(str(tmp_path_factory.mktemp("q") / "q.db"))
    ids = {k: m.add(v).id for k, v in CORPUS.items()}
    yield m, ids
    m.close()


def test_recall_at_3_on_keyword_search(loaded):
    m, ids = loaded
    hits, misses = 0, []
    for q, key in QUERIES:
        top = [r.memory.id for r in m.search(q, limit=3, touch=False)]
        if ids[key] in top:
            hits += 1
        else:
            misses.append(q)
    rate = hits / len(QUERIES)
    print(f"recall@3 = {rate:.2f}; misses: {misses}")
    assert rate >= 0.75, f"recall@3 dropped to {rate:.2f}; misses: {misses}"


def test_irrelevant_queries_return_little(loaded):
    m, _ = loaded
    for q in ["quantum chromodynamics lattice", "xyzzy plugh", "what is the capital of Mongolia"]:
        assert len(m.search(q, limit=5, touch=False)) <= 1
