"""Small text helpers: tokenising, FTS5 query building, similarity."""
from __future__ import annotations

import re

_WORD = re.compile(r"[^\W_]+", re.UNICODE)

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers him his how i if in into is it its just me more most my no nor not of off on
    once only or other our out over own same she should so some such than that the their them then there
    these they this those through to too under until up very was we were what when where which while who
    whom why will with would you your yours tell know please hey hi hello thanks thank ok okay""".split()
)


def tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if len(t) > 1 or t.isdigit()]


def content_tokens(text: str) -> list[str]:
    return [t for t in tokens(text) if t not in STOPWORDS]


def normalize(text: str) -> str:
    return " ".join(tokens(text))


def jaccard(a: str, b: str) -> float:
    sa, sb = set(content_tokens(a)), set(content_tokens(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def fts_query(text: str, max_terms: int = 24) -> str:
    """Turn free text into a safe FTS5 OR-query ('' if nothing searchable)."""
    seen: dict[str, None] = {}
    for t in content_tokens(text):
        seen.setdefault(t, None)
        if len(seen) >= max_terms:
            break
    return " OR ".join(f'"{t}"' for t in seen)
