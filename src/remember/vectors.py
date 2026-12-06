"""Vector helpers. Pure-Python by default; uses numpy automatically when installed."""
from __future__ import annotations

import math
from array import array
from typing import Sequence

try:  # optional accelerator
    import numpy as _np
except Exception:  # pragma: no cover
    _np = None


def pack(vec: Sequence[float]) -> bytes:
    """L2-normalise and pack as float32 so cosine similarity == dot product."""
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return array("f", (x / norm for x in vec)).tobytes()


def unpack(blob: bytes) -> array:
    a = array("f")
    a.frombytes(blob)
    return a


def top_k(query: bytes, rows: list[tuple[str, bytes]], k: int) -> list[tuple[str, float]]:
    """Cosine top-k over packed unit vectors. Skips rows whose dimension differs."""
    if not rows:
        return []
    q = unpack(query)
    dim = len(q)
    rows = [(i, b) for i, b in rows if len(b) == dim * 4]
    if not rows:
        return []
    if _np is not None:
        mat = _np.frombuffer(b"".join(b for _, b in rows), dtype=_np.float32).reshape(len(rows), dim)
        scores = mat @ _np.frombuffer(query, dtype=_np.float32)
        order = _np.argsort(-scores)[:k]
        return [(rows[i][0], float(scores[i])) for i in order]
    scored = [(i, sum(x * y for x, y in zip(q, unpack(b)))) for i, b in rows]
    scored.sort(key=lambda t: -t[1])
    return scored[:k]
