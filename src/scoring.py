"""Rules shared by every study that scores a prediction: ties, winners, ranks and verdicts."""
from __future__ import annotations

import numpy as np


def verdict(holds: bool) -> str:
    """Verdict text of one prediction."""
    return "correct" if holds else "wrong"


def tied(a: float, b: float, tolerance: float) -> bool:
    """Equal within ``tolerance`` relative to the larger magnitude."""
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def best_percentile(scores: dict[float, float], tolerance: float) -> float:
    """Grid minimum; among MSEs tied with the minimum the larger percentile wins."""
    low = min(scores.values())
    return max(p for p, v in scores.items() if tied(v, low, tolerance))


def winners(mse: dict[str, float], tolerance: float) -> set[str]:
    """Every method tied with the lowest MSE."""
    low = min(mse.values())
    return {name for name, v in mse.items() if tied(v, low, tolerance)}


def rank(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), as used by Spearman's coefficient."""
    order = np.argsort(values, kind="mergesort")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    ordered = values[order]
    first = np.r_[True, ordered[1:] != ordered[:-1]]
    dense = first.cumsum()[inverse]
    edges = np.r_[np.nonzero(first)[0], values.size]
    return 0.5 * (edges[dense] + edges[dense - 1] + 1)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation; NaN when one side is constant."""
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])
