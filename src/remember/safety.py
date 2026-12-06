"""Heuristics that stop obviously sensitive strings from being memorised.

This is a best-effort guard, not a DLP system: it catches common key formats, passwords stated in prose,
card numbers and SSNs so a chatty model does not quietly write them into a plaintext database.
"""
from __future__ import annotations

import re
from typing import Optional

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("API key", re.compile(r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{16,}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("AWS key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")),
    ("password", re.compile(r"\b(?:password|passwd|passcode|pin|secret|api[ _-]?key|token)\s*(?:is|=|:)\s*\S{4,}", re.I)),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("long token", re.compile(r"\b[A-Za-z0-9+/_-]{40,}={0,2}(?=\s|$|[.,;])")),
]
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def detect_secret(text: str) -> Optional[str]:
    """Return a short label for the kind of secret found, or None."""
    for label, pat in _PATTERNS:
        if pat.search(text):
            return label
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return "card number"
    return None
