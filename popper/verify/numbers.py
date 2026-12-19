"""Number parsing, unit conversion, and tolerance comparison."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .normalize import normalize

_NUM = r"[-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+"
_PM = r"(?:\+/-|\+-|\\pm)"
NUM_RE = re.compile(_NUM)
PM_RE = re.compile(rf"^\s*({_NUM})\s*(?:{_PM}\s*({_NUM}))?\s*(%)?")

# unit -> (dimension, factor to base)
UNITS = {
    "percent": ("ratio", 0.01), "%": ("ratio", 0.01), "fraction": ("ratio", 1.0), "ratio": ("ratio", 1.0),
    "ms": ("time", 1e-3), "s": ("time", 1.0), "sec": ("time", 1.0), "seconds": ("time", 1.0),
    "min": ("time", 60.0), "h": ("time", 3600.0), "us": ("time", 1e-6),
    "kb": ("size", 1e3), "mb": ("size", 1e6), "gb": ("size", 1e9),
    "pp": ("points", 1.0), "points": ("points", 1.0), "": ("none", 1.0), "none": ("none", 1.0),
}


@dataclass
class Parsed:
    value: float
    uncertainty: float | None
    decimals: int
    pct: bool


def decimals_of(s: str) -> int:
    s = s.replace(",", ".")
    if "e" in s.lower():
        s = re.split("[eE]", s)[0]
    return len(s.split(".")[1]) if "." in s else 0


def parse_number(text: str) -> Parsed | None:
    t = normalize(text).replace("$", "")
    m = PM_RE.match(t)
    if not m:
        return None
    raw = m.group(1)
    v = float(raw.replace(",", "."))
    u = float(m.group(2).replace(",", ".")) if m.group(2) else None
    return Parsed(v, u, decimals_of(raw), bool(m.group(3)))


def all_numbers(text: str) -> list[str]:
    return NUM_RE.findall(normalize(text))


def to_base(value: float, unit: str) -> tuple[float, str]:
    dim, f = UNITS.get(unit.lower().strip(), ("custom:" + unit.lower().strip(), 1.0))
    return value * f, dim


def numbers_match(reported_text_value: float, reported_decimals: int, reported_unit: str,
                  claimed_value: float, claimed_unit: str) -> tuple[bool, str]:
    """Does the claimed normalized value equal the value found in the text, after unit
    conversion, within half a unit of the last reported digit (expressed in the base unit)?"""
    a, da = to_base(reported_text_value, reported_unit)
    b, db = to_base(claimed_value, claimed_unit)
    if da != db:
        return False, f"unit dimension mismatch {da} vs {db}"
    _, f = UNITS.get(reported_unit.lower().strip(), ("", 1.0))
    tol = 0.5 * (10 ** -reported_decimals) * f + 1e-12
    if abs(a - b) <= tol:
        return True, "ok"
    return False, f"{a:.6g} vs {b:.6g} exceeds tolerance {tol:.3g}"


def unit_from_header(*texts: str) -> str:
    """Infer a unit from header/caption text."""
    blob = " ".join(normalize(t).lower() for t in texts if t)
    if "%" in blob or "percent" in blob or "accuracy (%)" in blob or "acc (%)" in blob:
        return "percent"
    if re.search(r"\(ms\)|milliseconds|\bms\b", blob):
        return "ms"
    if re.search(r"\(s\)|seconds|\bsec\b", blob):
        return "s"
    if re.search(r"\(min\)|minutes", blob):
        return "min"
    if re.search(r"\(h\)|hours", blob):
        return "h"
    return ""
