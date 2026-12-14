"""Jain's Fairness Index and Weighted Jain's Fairness Index calculations."""

from typing import Dict, Sequence
from backend.config import MODEL_NAMES


FAIRNESS_DOCUMENTATION: str = (
    "Jain's Fairness Index J(x) = (sum(x_i))^2 / (n * sum(x_i^2)) ranges from 1/n "
    "(single-queue monopoly) to 1.0 (perfect parity across n=3 queues, where 1/3 = 0.3333). "
    "Equal Fairness evaluates raw dispatch counts x_i = count_i, rewarding equal sharing "
    "regardless of model size or priority. Weighted Fairness evaluates normalized shares "
    "x_i = count_i / weight_i, so J = 1.0 when dispatches match configured WRR weights "
    "(e.g., 2:1:1). Limitations: (1) It measures aggregate dispatch count symmetry over a "
    "window rather than short-term jitter or per-request tail latency; (2) when a queue "
    "naturally empties because a model receives fewer arrivals, a work-conserving scheduler "
    "dispatches other queues, lowering raw J even without starvation; (3) equal dispatch counts "
    "do not equalize GPU compute time when models have different sizes."
)


def jains_fairness_index(values: Sequence[float]) -> float:
    """Calculate Jain's Fairness Index: (sum(x))^2 / (n * sum(x^2)).

    Returns 0.0 for empty input or all-zero allocations.
    Raises ValueError if any input allocation is negative.
    """
    n = len(values)
    if n == 0:
        return 0.0

    floats = [float(v) for v in values]
    if any(v < 0.0 for v in floats):
        raise ValueError("Fairness input values must be non-negative.")

    total = sum(floats)
    if total == 0.0:
        return 0.0

    sum_sq = sum(v * v for v in floats)
    if sum_sq == 0.0:
        return 0.0

    score = (total * total) / (n * sum_sq)
    return min(1.0, max(0.0, score))


def weighted_jains_fairness_index(
    dispatch_counts: Dict[str, int],
    weights: Dict[str, int],
    model_names: Sequence[str] = MODEL_NAMES,
) -> float:
    """Calculate Jain's Fairness Index over weight-normalized dispatch counts x_i = count_i / w_i."""
    normalized: list[float] = []
    for name in model_names:
        w = weights.get(name)
        if w is None or w <= 0:
            raise ValueError(f"Weight for '{name}' must be > 0, got {w!r}.")
        count = dispatch_counts.get(name, 0)
        if count < 0:
            raise ValueError(f"Dispatch count for '{name}' must be >= 0, got {count}.")
        normalized.append(float(count) / float(w))

    return jains_fairness_index(normalized)
