"""Shared helpers: hashing, canonical JSON, token estimation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ZERO_HASH = "0" * 64
WINDOW = 4_194_304
PRICE_IN, PRICE_OUT, PRICE_CACHED = 0.10, 0.50, 0.01  # USD per 1M tokens


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_text(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def estimate_tokens(text: str) -> int:
    """The single token-count function. Always an ESTIMATE (chars/3.5); the
    Savant tokenizer is not available offline. Use API usage when available."""
    return math.ceil(len(text) / 3.5)


def cost_usd(prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
    uncached = max(prompt_tokens - cached_tokens, 0)
    return (uncached * PRICE_IN + cached_tokens * PRICE_CACHED + completion_tokens * PRICE_OUT) / 1e6
