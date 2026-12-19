"""Statistical checks computed in code (never by the model)."""
from __future__ import annotations

import math


def _phi(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def interval(mean: float, unc: float | None) -> tuple[float, float]:
    u = unc or 0.0
    return mean - u, mean + u


def intervals_overlap(m1: float, u1: float | None, m2: float, u2: float | None) -> bool:
    a, b = interval(m1, u1)
    c, d = interval(m2, u2)
    return max(a, c) <= min(b, d)


def effect_direction(m1: float, m2: float, eps: float = 0.0) -> int:
    d = m1 - m2
    return 0 if abs(d) <= eps else (1 if d > 0 else -1)


def cohens_d(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int) -> float | None:
    if n1 < 2 or n2 < 2:
        return None
    sp = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    return (m1 - m2) / sp if sp > 0 else None


def magnitude_label(d: float) -> str:
    a = abs(d)
    return "negligible" if a < 0.2 else "small" if a < 0.5 else "medium" if a < 0.8 else "large"


def power_two_sample(d: float, n1: int, n2: int, alpha_z: float = 1.959964) -> float:
    """Normal-approximation power of a two-sided two-sample test for standardized effect d."""
    se = math.sqrt(1 / n1 + 1 / n2)
    ncp = abs(d) / se
    return _phi(ncp - alpha_z) + _phi(-ncp - alpha_z)


def power_flag(d: float | None, n1: int | None, n2: int | None, threshold: float = 0.8) -> dict:
    if d is None or not n1 or not n2:
        return {"status": "unknown", "reason": "missing effect size or sample sizes"}
    p = power_two_sample(d, n1, n2)
    return {"status": "underpowered" if p < threshold else "ok", "power": round(p, 4)}


def compare_results(a: dict, b: dict) -> dict:
    """a, b: {'value','uncertainty'?, 'n'?, 'sd'?}. Returns code-computed comparison."""
    out = {"overlap": intervals_overlap(a["value"], a.get("uncertainty"), b["value"], b.get("uncertainty")),
           "direction": effect_direction(a["value"], b["value"]), "diff": a["value"] - b["value"]}
    if all(k in a and k in b for k in ("sd", "n")):
        d = cohens_d(a["value"], a["sd"], a["n"], b["value"], b["sd"], b["n"])
        out["cohens_d"] = d
        if d is not None:
            out["magnitude"] = magnitude_label(d)
        out["power"] = power_flag(d, a["n"], b["n"])
    return out
