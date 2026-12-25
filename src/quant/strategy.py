"""Giao diện chung mà bốn phương án phải theo."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from src.quant.ops import ops_for
from src.quant.ops_base import ArrayOps, TensorStats
from src.quant.quantize import QuantResult, quantize_tensor


@dataclass(frozen=True, slots=True)
class ThresholdRequest:
    """Đầu vào của một phương án: ``values`` (NumPy hoặc PyTorch), số ``bits``, thống kê tính sẵn nếu có, và cỡ khúc."""

    values: Any
    bits: int
    stats: TensorStats | None = None
    chunk_elements: int = 4_194_304

    def resolved_stats(self, ops: ArrayOps) -> TensorStats:
        """Thống kê có sẵn, hoặc tính mới bằng ``ops``."""
        return self.stats if self.stats is not None else ops.stats(self.values)

    def abs_moments(self, ops: ArrayOps) -> tuple[float, float]:
        """``(E|x|, max|x|)`` từ thống kê có sẵn, hoặc từ một lượt đọc (không tính kurtosis)."""
        if self.stats is not None:
            return self.stats.mean_abs, self.stats.max_abs
        return ops.abs_moments(self.values)


class ClipStrategy(ABC):
    """Lớp cha của mọi phương án: ``select`` chọn ngưỡng, ``quantize`` lượng tử và trả phân rã sai số."""

    name: str
    theoretical_complexity: str
    granularity: str = "per_tensor"

    @abstractmethod
    def select(self, request: ThresholdRequest) -> float:
        """Ngưỡng ``c`` không âm đại diện cho ``request``."""

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Lượng tử ``request.values`` theo phương án này."""
        backend = ops_for(request.values)
        threshold = self.select(request)
        return quantize_tensor(request.values, bits=request.bits, threshold=threshold, ops=backend)

    def __call__(self, request: ThresholdRequest) -> float:
        """Gọi thẳng đối tượng tương đương gọi ``select``."""
        return self.select(request)

    def __repr__(self) -> str:
        """Tên lớp."""
        return f"{self.__class__.__name__}()"
