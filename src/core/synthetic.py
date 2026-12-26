"""Dữ liệu tổng hợp có seed, dùng chung cho các thí nghiệm CPU."""
from __future__ import annotations

import math

import numpy as np


class SyntheticGenerator:
    """Các mẫu tổng hợp; cùng seed thì cùng dữ liệu."""

    @staticmethod
    def gaussian(seed: int, size: int) -> np.ndarray:
        """``size`` số N(0, 1) FP64, dùng cho phép đo độ phức tạp."""
        return np.random.default_rng(seed).normal(size=size)

    @staticmethod
    def laplace_sample(seed: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Mẫu Laplace có phương sai 1, thứ tự chọn vị trí ngoại lai và dấu của ngoại lai."""
        rng = np.random.default_rng(seed)
        return rng.laplace(0.0, 1 / math.sqrt(2), size), rng.permutation(size), rng.choice([-1, 1], size)

    @staticmethod
    def with_outlier_spike(values: np.ndarray, multiplier: float) -> dict[str, np.ndarray]:
        """``{'original', 'outlier'}``; bản thứ hai nhân riêng phần tử lớn nhất với ``multiplier``."""
        outlier = values.copy()
        outlier[np.argmax(np.abs(outlier))] *= multiplier
        return {"original": values, "outlier": outlier}
