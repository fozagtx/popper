"""Bootstrap confidence intervals over ground-truth items."""
from __future__ import annotations

import random


def bootstrap_ci(values: list[float], n: int = 2000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap CI of the mean of per-item indicators."""
    if not values:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return {"mean": sum(values) / k, "lo": means[int(alpha / 2 * n)], "hi": means[int((1 - alpha / 2) * n) - 1], "n": k}
