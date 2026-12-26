"""Luật chấm dùng chung cho mọi thí nghiệm: hòa, thắng, hạng và phán quyết.

Phụ trách: TV3.
"""
from __future__ import annotations

import numpy as np


def verdict(holds: bool) -> str:
    """Chữ phán quyết ``correct`` hoặc ``wrong``."""
    return "correct" if holds else "wrong"


def tied(a: float, b: float, tolerance: float) -> bool:
    """Hai số bằng nhau khi lệch không quá ``tolerance`` lần số lớn hơn."""
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def best_percentile(scores: dict[float, float], tolerance: float) -> float:
    """Phân vị có MSE thấp nhất; các phân vị hòa với nó thì lấy phân vị lớn nhất."""
    low = min(scores.values())
    return max(p for p, v in scores.items() if tied(v, low, tolerance))


def winners(mse: dict[str, float], tolerance: float) -> set[str]:
    """Mọi phương án hòa với MSE thấp nhất."""
    low = min(mse.values())
    return {name for name, v in mse.items() if tied(v, low, tolerance)}


def rank(values: np.ndarray) -> np.ndarray:
    """Hạng trung bình như trong hệ số Spearman: các giá trị bằng nhau nhận cùng một hạng."""
    order = np.argsort(values, kind="mergesort")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    ordered = values[order]
    first = np.r_[True, ordered[1:] != ordered[:-1]]
    dense = first.cumsum()[inverse]
    edges = np.r_[np.nonzero(first)[0], values.size]
    return 0.5 * (edges[dense] + edges[dense - 1] + 1)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Tương quan hạng Spearman; NaN nếu một bên là hằng số."""
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])
