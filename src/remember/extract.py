"""Turn conversation text into memory operations.

Two extractors:
  * LLM extractor  - asks the local model for facts as JSON; sees related existing memories so it can
                     replace outdated ones instead of piling up contradictions.
  * Heuristic      - regex rules, zero model calls; used as a fallback and as the offline default.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Optional

from .store import MemoryItem

KINDS = ("fact", "preference", "event", "note")


@dataclass
class Candidate:
    text: str
    kind: str = "fact"
    importance: float = 0.5
    replaces: Optional[str] = None   # id of an existing memory this supersedes
    slot: Optional[str] = None       # heuristic: text prefix identifying the same attribute


@dataclass
class Extraction:
    candidates: list[Candidate]
    forget: list[str]


SYSTEM_PROMPT = """You maintain long-term memory for an AI assistant. Read the USER MESSAGE and extract only \
durable information worth remembering in future conversations: personal facts, preferences, goals, projects, \
people, decisions, and explicit requests to remember something. Ignore small talk, questions, and one-off tasks.

Write each memory as one short, self-contained sentence in third person ("The user ...").
EXISTING MEMORIES are listed with ids. If a new fact replaces or corrects one, set "replaces" to its id. \
If the user asks to forget something, put the id in "forget". Do not repeat facts that are already stored.

Reply with ONLY JSON:
{"memories":[{"text":"...","kind":"fact|preference|event|note","importance":0.0-1.0,"replaces":null}],"forget":[]}
If nothing is worth remembering reply {"memories":[],"forget":[]}."""


def build_messages(user_text: str, related: list[MemoryItem]) -> list[dict]:
    existing = "\n".join(f"- [{m.id}] {m.content}" for m in related) or "(none)"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"EXISTING MEMORIES:\n{existing}\n\nUSER MESSAGE:\n{user_text}"},
    ]


def parse_llm_output(raw: str, valid_ids: set[str]) -> Extraction:
    """Tolerant JSON parsing: small models wrap JSON in prose or code fences."""
    raw = raw.strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return Extraction([], [])
    try:
        data = json.loads(raw[start:end + 1])
    except ValueError:
        return Extraction([], [])
    if not isinstance(data, dict):
        return Extraction([], [])
    out: list[Candidate] = []
    for m in data.get("memories") or []:
        if isinstance(m, str):
            m = {"text": m}
        if not isinstance(m, dict):
            continue
        text = str(m.get("text") or "").strip()
        if len(text) < 4:
            continue
        kind = m.get("kind") if m.get("kind") in KINDS else "fact"
        try:
            imp = min(1.0, max(0.0, float(m.get("importance", 0.5))))
        except (TypeError, ValueError):
            imp = 0.5
        rep = m.get("replaces")
        out.append(Candidate(text, kind, imp, rep if rep in valid_ids else None))
    forget = [i for i in (data.get("forget") or []) if isinstance(i, str) and i in valid_ids]
    return Extraction(out, forget)


# ---- heuristic extractor ---------------------------------------------------
_NAME = r"[A-Z][\w'’-]*(?: [A-Z][\w'’-]*){0,2}"
_RULES: list[tuple[re.Pattern, str, str, str, float, Optional[str]]] = [
    # (pattern, template, kind, ..., importance, slot)
    (re.compile(rf"\b(?i:my name is) ({_NAME})"), "The user's name is {0}.", "fact", "", 0.9, "The user's name is"),
    (re.compile(rf"\b(?i:call me|i go by) ({_NAME})"), "The user's name is {0}.", "fact", "", 0.9, "The user's name is"),
    (re.compile(rf"\bi (?:live|am living|reside) in ([\w ,'’.-]{{2,40}})", re.I), "The user lives in {0}.", "fact", "", 0.7, "The user lives in"),
    (re.compile(rf"\bi(?:'m| am) from ([\w ,'’.-]{{2,40}})", re.I), "The user is from {0}.", "fact", "", 0.6, "The user is from"),
    (re.compile(r"\bi work (?:at|for) ([\w &.'’-]{2,40})", re.I), "The user works at {0}.", "fact", "", 0.7, "The user works at"),
    (re.compile(r"\bi work as (?:a |an )?([\w &.'’-]{2,40})", re.I), "The user works as {0}.", "fact", "", 0.7, "The user works as"),
    (re.compile(r"\bmy (?:favou?rite) ([\w ]{2,25}) is ([\w &.'’-]{1,40})", re.I), "The user's favorite {0} is {1}.", "preference", "", 0.7, None),
    (re.compile(r"\bi(?: really| absolutely)? (love|like|enjoy|prefer|hate|dislike) ([\w &.'’,-]{2,50})", re.I), "The user {0}s {1}.", "preference", "", 0.6, None),
    (re.compile(r"\bi(?:'m| am) allergic to ([\w ,&'’-]{2,40})", re.I), "The user is allergic to {0}.", "fact", "", 0.95, None),
    (re.compile(r"\bi(?:'m| am) (?:working on|building) ([\w &.'’,-]{3,60})", re.I), "The user is working on {0}.", "fact", "", 0.6, None),
    (re.compile(r"\bmy birthday is ([\w ,]{3,25})", re.I), "The user's birthday is {0}.", "fact", "", 0.8, "The user's birthday is"),
    (re.compile(rf"\b(?i:my (dog|cat|wife|husband|partner|girlfriend|boyfriend|brother|sister|mom|dad|son|daughter|boss|friend) "
                rf"(?:is )?(?:called|named)) ({_NAME})"), "The user's {0} is named {1}.", "fact", "", 0.7, None),
    (re.compile(r"\bi(?:'m| am) (?:a |an )?(vegetarian|vegan|pescatarian|diabetic|left-handed|colou?rblind)", re.I), "The user is {0}.", "fact", "", 0.9, None),
    (re.compile(r"\bi (?:don't|do not|dont) (like|eat|drink|use|want) ([\w &'’-]{2,40})", re.I), "The user does not {0} {1}.", "preference", "", 0.6, None),
    (re.compile(r"\bi speak ([\w ,&]{3,40})", re.I), "The user speaks {0}.", "fact", "", 0.6, None),
    (re.compile(r"\bi(?:'m| am) learning ([\w &.'’+#-]{2,40})", re.I), "The user is learning {0}.", "fact", "", 0.6, None),
    (re.compile(r"\bi use ([\w &.'’+#-]{2,30}) (?:for|to) ([\w &.'’,-]{3,40})", re.I), "The user uses {0} for {1}.", "fact", "", 0.5, None),
]
_REMEMBER = re.compile(r"^\s*(?:please\s+)?(?:remember|don'?t forget|keep in mind|note)(?: that| this:?)?[:,]?\s+(.{4,300})$", re.I)
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def heuristic_extract(user_text: str) -> Extraction:
    out: list[Candidate] = []
    for sentence in _SPLIT.split(user_text):
        s = sentence.strip()
        if not s or s.endswith("?"):
            continue
        m = _REMEMBER.match(s)
        if m:
            out.append(Candidate(m.group(1).strip().rstrip("."), "note", 0.9))
            continue
        for pat, tpl, kind, _, imp, slot in _RULES:
            hit = pat.search(s)
            if not hit:
                continue
            groups = [g.strip(" .,!") for g in hit.groups()]
            if any(len(g) < 2 for g in groups):
                continue
            if tpl.startswith(("The user {0}s", "The user's {0} is named", "The user does not {0}")):   # normalise verb/relation
                groups[0] = groups[0].lower()
            out.append(Candidate(tpl.format(*groups), kind, imp, slot=slot))
            break
    return Extraction(out, [])
