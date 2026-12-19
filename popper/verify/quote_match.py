"""Verbatim quote matching: exact (after normalization) then fuzzy >= 0.97, numbers preserved."""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .normalize import normalize
from .numbers import NUM_RE

FUZZY_MIN = 0.97


@dataclass
class QuoteResult:
    ok: bool
    mode: str  # exact | fuzzy | none
    score: float
    matched: str = ""


def _nums(s: str) -> list[str]:
    return NUM_RE.findall(s)


def match_quote(quote: str, text: str) -> QuoteResult:
    q, t = normalize(quote), normalize(text)
    if not q:
        return QuoteResult(False, "none", 0.0)
    if q in t:
        return QuoteResult(True, "exact", 1.0, q)
    # fuzzy: sliding word windows of the quote's length (+/- 2 words); numbers must be identical
    qw, tw = q.split(" "), t.split(" ")
    n = len(qw)
    best = (0.0, "")
    qnums = _nums(q)
    for width in range(max(1, n - 2), n + 3):
        for i in range(0, max(len(tw) - width + 1, 0)):
            cand = " ".join(tw[i:i + width])
            sm = difflib.SequenceMatcher(None, q, cand, autojunk=False)
            if sm.real_quick_ratio() < FUZZY_MIN or sm.quick_ratio() < FUZZY_MIN:
                continue
            r = sm.ratio()
            if r > best[0]:
                best = (r, cand)
    if best[0] >= FUZZY_MIN and _nums(best[1]) == qnums and _only_noise_edits(q, best[1]):
        return QuoteResult(True, "fuzzy", round(best[0], 4), best[1])
    return QuoteResult(False, "none", round(best[0], 4), best[1])


def _only_noise_edits(q: str, cand: str) -> bool:
    """Fuzzy matches may differ only by extraction noise: spacing/segmentation, or per-word typos (word
    similarity >= 0.8). Replacing, inserting or deleting a whole word (e.g. 'is' -> 'never') is NOT noise."""
    if q.replace(" ", "") == cand.replace(" ", ""):
        return True
    a, b = q.split(" "), cand.split(" ")
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        if op != "replace" or (i2 - i1) != (j2 - j1):
            return False
        for x, y in zip(a[i1:i2], b[j1:j2]):
            if difflib.SequenceMatcher(None, x, y).ratio() < 0.8:
                return False
    return True


def cell_text_equal(quote: str, cell: str) -> bool:
    nq, nc = normalize(quote), normalize(cell)
    nq, nc = re.sub(r"\s*\+/-\s*", "+/-", nq), re.sub(r"\s*\+/-\s*", "+/-", nc)
    return nq == nc
