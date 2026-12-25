"""Dữ liệu tổng hợp có seed, dùng chung cho các thí nghiệm CPU."""
from __future__ import annotations

import numpy as np


class SyntheticGenerator:
    """Các mẫu tổng hợp; cùng seed thì cùng dữ liệu."""

    @staticmethod
    def gaussian(seed: int, size: int) -> np.ndarray:
        """``size`` số N(0, 1) FP64, dùng cho phép đo độ phức tạp."""
        return np.random.default_rng(seed).normal(size=size)

    @staticmethod
    def laplace_with_outliers(
        seed: int,
        size: int,
        fraction: float,
        severity: float,
    ) -> np.ndarray:
        """Mẫu Laplace(0, 1), trong đó tỉ lệ ``fraction`` phần tử bị thay bằng ngoại lai ``severity``·σ."""
        rng = np.random.default_rng(seed)
        base = rng.laplace(size=size)
        order = rng.permutation(base.size)
        count = round(base.size * fraction)
        tensor = base.copy()
        tail_indices = order[:count]
        tensor[tail_indices] = np.where(base[tail_indices] < 0, -severity, severity) * base.std()
        return tensor

    @staticmethod
    def with_outlier_spike(values: np.ndarray, multiplier: float) -> dict[str, np.ndarray]:
        """``{'original', 'outlier'}``; bản thứ hai nhân riêng phần tử lớn nhất với ``multiplier``."""
        outlier = values.copy()
        outlier[np.argmax(np.abs(outlier))] *= multiplier
        return {"original": values, "outlier": outlier}
