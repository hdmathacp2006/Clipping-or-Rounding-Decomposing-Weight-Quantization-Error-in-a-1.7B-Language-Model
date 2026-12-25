"""Giao diện chung của hai bộ phép toán lượng tử: ``ops_numpy.py`` (CPU) và ``ops_torch.py`` (GPU). Cả hai tính bằng FP64."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True, slots=True)
class TensorStats:
    """Thống kê của một tensor.

    ``n``: số phần tử; ``mean_abs``: E|x|; ``max_abs``: max|x|; ``std``: độ lệch chuẩn; ``kurtosis``: độ nhọn trừ 3 (Gauss là 0);
    ``outlier_ratio``: max|x| / std (0 nếu std bằng 0).
    """

    n: int
    mean_abs: float
    max_abs: float
    std: float
    kurtosis: float
    outlier_ratio: float


@runtime_checkable
class ArrayOps(Protocol):
    """Những phép toán mà mỗi thư viện mảng phải có."""

    name: str

    def stats(self, values: Any) -> TensorStats:
        """``TensorStats`` của ``values``."""
        ...

    def abs_moments(self, values: Any) -> tuple[float, float]:
        """``(E|x|, max|x|)`` trong một lượt đọc; ngưỡng per-tensor chỉ cần hai số này."""
        ...

    def clip_round_int8(
        self,
        values_f64: Any,
        threshold: float,
        qmax: int,
        bias: float = 0.0,
    ) -> tuple[Any, Any, float]:
        """Cắt về ``[-threshold, threshold]``, chia bước rồi làm tròn thành mã int8."""
        ...

    def dequantize_codes(self, codes: Any, scale: float) -> Any:
        """Giá trị FP64 khôi phục từ mã nguyên: ``code * scale``."""
        ...

    def abs_histogram(
        self,
        values: Any,
        bins: int,
        chunk_elements: int = 1_048_576,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Histogram của ``|values|`` trên ``[0, max|x|]``: số đếm và biên các ô."""
        ...

    def chunk_error_sums(
        self,
        original: Any,
        clipped: Any,
        restored: Any,
        threshold: float,
    ) -> tuple[int, float, float, float, float, int]:
        """``(n, Σe_clip², Σe_round², 2Σe_clip·e_round, Σe_total², số phần tử bị cắt)``."""
        ...

    def pack_int4(self, codes: Any) -> Any:
        """Ghép hai mã INT4 có dấu ``[-7, 7]`` vào một byte."""
        ...

    def unpack_int4(self, packed: Any, shape: tuple[int, ...]) -> Any:
        """Tách byte đã ghép thành mã ``int8`` có dạng ``shape``."""
        ...

    def group_max_abs_mean(self, values: Any, group_size: int) -> float:
        """Trung bình của ``max|x_g|`` trên các nhóm."""
        ...

    def group_half_range_mean(self, values: Any, group_size: int) -> float:
        """Trung bình nửa khoảng của nhóm: ``(max(0, max x_g) - min(0, min x_g)) / 2``."""
        ...

    def quantize_groupwise_sym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
        thresholds: Any | None = None,
    ) -> tuple[Any, Any, Any, float, float, tuple[int, float, float, float, float, int]]:
        """Lượng tử đối xứng từng nhóm liên tiếp; trả mã, trọng số khôi phục, scale và tổng sai số."""
        ...

    def quantize_groupwise_asym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
        step_factors: Any | None = None,
    ) -> tuple[Any, Any, Any, Any, float, float, tuple[int, float, float, float, float, int]]:
        """Lượng tử bất đối xứng từng nhóm liên tiếp; như trên, thêm zero-point."""
        ...


def is_torch_tensor(value: Any) -> bool:
    """``value`` có phải tensor PyTorch không (không tự nạp torch)."""
    return type(value).__module__.startswith("torch")
