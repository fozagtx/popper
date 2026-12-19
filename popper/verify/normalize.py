"""Text normalization used before any quote comparison."""
from __future__ import annotations

import re
import unicodedata

_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl",
              "ﬅ": "st", "ﬆ": "st", "Ĳ": "IJ", "ĳ": "ij", "Œ": "OE", "œ": "oe"}
_QUOTES = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "`": "'",
           "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"'}
_DASHES = {c: "-" for c in "‐‑‒–—―−⁃﹘﹣－"}
_MATH = {"×": "x", "⋅": "*", "·": "*", "≤": "<=", "≥": ">=", "≠": "!=",
         "±": "+/-", "≈": "~", "∼": "~", "→": "->", "μ": "u", "µ": "u",
         "∗": "*", "•": "*", "…": "..."}
_HYPH = re.compile(r"(\w)[-­]\s*\n\s*(\w)")
_WS = re.compile(r"\s+")


def normalize(text: str, *, keep_case: bool = True) -> str:
    """NFKC, ligatures, soft hyphens, line-break hyphenation, quotes, dashes, math, whitespace."""
    if not text:
        return ""
    for k, v in _LIGATURES.items():
        text = text.replace(k, v)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")
    text = _HYPH.sub(r"\1\2", text)
    for table in (_QUOTES, _DASHES, _MATH):
        for k, v in table.items():
            text = text.replace(k, v)
    text = text.replace(" ", " ")
    text = _WS.sub(" ", text).strip()
    return text if keep_case else text.lower()


def loose(text: str) -> str:
    """Even looser form for locating a span (spaces around +/- and punctuation removed)."""
    t = normalize(text)
    return re.sub(r"\s*(\+/-)\s*", r"\1", t)
