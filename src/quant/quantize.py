"""Lượng tử đều (đối xứng và bất đối xứng) và phân rã MSE thành phần cắt và phần làm tròn.

    e = e_clip + e_round,   e_clip = w - clamp(w),   e_round = clamp(w) - restored
    MSE_total = MSE_clip + MSE_round + MSE_cross

``MSE_cross = 2·E[e_clip·e_round]`` bằng 0 vì mỗi trọng số chỉ có một nguồn sai số: trọng số không bị cắt có ``e_clip = 0``, trọng số
bị cắt rơi đúng vào mức ngoài cùng nên ``e_round = 0``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.quant.ops import ops_for
from src.quant.ops_base import ArrayOps
from src.quant.ops_numpy import NUMPY_OPS


@dataclass(frozen=True, slots=True)
class ErrorBreakdown:
    """Tổng bình phương từng loại sai số của một tensor, cộng dồn bằng FP64."""

    n: int
    sum_clip: float
    sum_round: float
    sum_cross: float
    sum_total: float
    clipped: int

    @classmethod
    def empty(cls) -> ErrorBreakdown:
        """Bộ cộng rỗng."""
        return cls(0, 0.0, 0.0, 0.0, 0.0, 0)

    def __add__(self, other: ErrorBreakdown) -> ErrorBreakdown:
        """Gộp hai phần rời nhau của cùng một tensor."""
        return ErrorBreakdown(
            n=self.n + other.n,
            sum_clip=self.sum_clip + other.sum_clip,
            sum_round=self.sum_round + other.sum_round,
            sum_cross=self.sum_cross + other.sum_cross,
            sum_total=self.sum_total + other.sum_total,
            clipped=self.clipped + other.clipped,
        )

    @property
    def mse_clip(self) -> float:
        """MSE do cắt."""
        return self.sum_clip / self.n if self.n else 0.0

    @property
    def mse_round(self) -> float:
        """MSE do làm tròn."""
        return self.sum_round / self.n if self.n else 0.0

    @property
    def mse_cross(self) -> float:
        """Số hạng chéo ``2·E[e_clip·e_round]``."""
        return self.sum_cross / self.n if self.n else 0.0

    @property
    def mse_total(self) -> float:
        """MSE toàn phần, đo thẳng từ ``w - restored``."""
        return self.sum_total / self.n if self.n else 0.0

    @property
    def clip_fraction(self) -> float:
        """Tỉ lệ phần tử bị cắt."""
        return self.clipped / self.n if self.n else 0.0

    @property
    def identity_residual(self) -> float:
        """``|mse_total - (mse_clip + mse_round + mse_cross)|``: chỉ còn sai số dấu phẩy động."""
        return abs(self.mse_total - (self.mse_clip + self.mse_round + self.mse_cross))

    @property
    def dominant_source(self) -> str:
        """``clip`` hoặc ``round``, tùy phần nào lớn hơn."""
        return "clip" if self.mse_clip > self.mse_round else "round"

    def to_row(self) -> dict[str, Any]:
        """Các MSE dưới dạng một dòng bảng."""
        return {
            "n": self.n,
            "mse_clip": self.mse_clip,
            "mse_round": self.mse_round,
            "mse_cross": self.mse_cross,
            "mse_total": self.mse_total,
            "clip_fraction": self.clip_fraction,
            "identity_residual": self.identity_residual,
            "dominant_source": self.dominant_source,
        }


@dataclass(frozen=True, slots=True)
class QuantResult:
    """Kết quả lượng tử một tensor: mã, trọng số khôi phục, ngưỡng, scale và phân rã sai số."""

    bits: int
    threshold: float
    scale: float
    codes: Any
    restored: Any
    breakdown: ErrorBreakdown


def bfloat16_bits(values: np.ndarray) -> np.ndarray:
    """FP32 → mẫu bit BF16 (uint16), làm tròn gần nhất, đúng nửa thì về số chẵn."""
    floats = np.ascontiguousarray(values, dtype="<f4").view("<u4")
    return ((floats + 0x7FFF + ((floats >> 16) & 1)) >> 16).astype(np.uint16)


def qmax_for_bits(bits: int) -> int:
    """Mã lớn nhất của lưới đối xứng: ``2^(b-1) - 1`` (7 ở INT4, 127 ở INT8)."""
    if bits < 2:
        raise ValueError(f"Bit-width must be >= 2, got {bits}.")
    return (1 << (bits - 1)) - 1


def abs_quantile(values: Any, percentile: float) -> float:
    """Phân vị của ``|values|`` trên cả tensor; ``1.0`` là giá trị lớn nhất."""
    magnitude = abs(values).reshape(-1)
    if percentile >= 1.0:
        return float(magnitude.max())
    return float(np.quantile(magnitude, percentile) if isinstance(values, np.ndarray) else magnitude.quantile(percentile))


def quantize_tensor(
    values: Any,
    bits: int,
    threshold: float,
    bias: float = 0.0,
    ops: ArrayOps | None = None,
) -> QuantResult:
    """Lượng tử đối xứng cả tensor với một ngưỡng ``threshold`` và phân rã MSE."""
    backend = ops or ops_for(values)
    qmax = qmax_for_bits(bits)
    clipped, codes, scale = backend.clip_round_int8(values, threshold, qmax, bias=bias)
    restored = backend.dequantize_codes(codes, scale)
    n, s_clip, s_round, s_cross, s_total, n_clipped = backend.chunk_error_sums(
        values, clipped, restored, threshold
    )
    breakdown = ErrorBreakdown(n, s_clip, s_round, s_cross, s_total, n_clipped)
    return QuantResult(bits, float(threshold), scale, codes, restored, breakdown)


def quantize_groupwise(
    values: Any,
    bits: int,
    group_size: int = 128,
    *,
    percentile: float = 1.0,
    thresholds: Any | None = None,
    ops: ArrayOps | None = None,
) -> tuple[QuantResult, Any]:
    """Lượng tử đối xứng, mỗi nhóm liên tiếp một scale; trả ``(kết quả, scales)``."""
    if group_size < 1:
        raise ValueError("Group size must be positive")
    qmax_for_bits(bits)
    backend = ops or ops_for(values)
    codes, restored, scales, mean_thresh, mean_scale, sums = backend.quantize_groupwise_sym(
        values,
        bits,
        group_size,
        percentile=percentile,
        thresholds=thresholds,
    )
    breakdown = ErrorBreakdown(*sums)
    return QuantResult(bits, mean_thresh, mean_scale, codes, restored, breakdown), scales


def quantize_groupwise_numpy(
    values: Any,
    bits: int,
    group_size: int,
    *,
    percentile: float = 1.0,
    thresholds: Any | None = None,
) -> tuple[QuantResult, Any]:
    """Như ``quantize_groupwise`` nhưng luôn dùng NumPy."""
    return quantize_groupwise(
        values,
        bits,
        group_size,
        percentile=percentile,
        thresholds=thresholds,
        ops=NUMPY_OPS,
    )


def quantize_groupwise_asym(
    values: Any,
    bits: int,
    group_size: int = 128,
    *,
    percentile: float = 1.0,
    step_factors: Any | None = None,
    ops: ArrayOps | None = None,
) -> tuple[QuantResult, Any, Any]:
    """Lượng tử bất đối xứng, mỗi nhóm một scale và một zero-point; trả ``(kết quả, scales, zero_points)``.

        scale = (x_max - x_min) / (2^b - 1),   z = round(-x_min / scale),   w' = (code - z) * scale
    """
    if group_size < 1:
        raise ValueError("Group size must be positive")
    backend = ops or ops_for(values)
    codes, restored, scales, zp_u8, mean_thresh, mean_scale, sums = backend.quantize_groupwise_asym(
        values,
        bits,
        group_size,
        percentile=percentile,
        step_factors=step_factors,
    )
    breakdown = ErrorBreakdown(*sums)
    return QuantResult(bits, mean_thresh, mean_scale, codes, restored, breakdown), scales, zp_u8
