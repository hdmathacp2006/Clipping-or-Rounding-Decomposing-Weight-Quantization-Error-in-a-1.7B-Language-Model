"""Phương án của ThanhVien1 (Phi Hùng): MinMax, một ngưỡng cho cả ma trận.

Phụ trách: TV1.
"""
from __future__ import annotations

from src.quant.ops import ops_for
from src.quant.strategy import ClipStrategy, ThresholdRequest


class MinMax(ClipStrategy):
    """Mốc so sánh: ``c = max|x|`` nên không cắt gì, mọi sai số là làm tròn."""

    name: str = "minmax"
    theoretical_complexity: str = "O(n)"
    granularity: str = "per_tensor"

    def select(self, request: ThresholdRequest) -> float:
        """``max|x|``, do đó ``mse_clip = 0``."""
        return float(request.abs_moments(ops_for(request.values))[1])
