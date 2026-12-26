"""Phương án của ThanhVien4 (Phúc Tài): Group128, mỗi nhóm 128 trọng số một scale đối xứng.

Phụ trách: TV4.
"""
from __future__ import annotations

from src.quant.ops import ops_for
from src.quant.quantize import QuantResult, quantize_groupwise
from src.quant.strategy import ClipStrategy, ThresholdRequest


class Group128Quant(ClipStrategy):
    """Lượng tử đối xứng theo nhóm, scale ``max|x_g| / qmax``.

    Không cắt gì ở P100, và một trọng số lớn chỉ làm thô bước của nhóm chứa nó. Nhóm là 128 phần tử liền nhau theo thứ tự hàng.
    Thời gian O(N): lấy max mỗi nhóm; khi ``percentile < 1`` thì ``np.quantile`` dùng thuật toán chọn, trung bình O(G) mỗi nhóm.
    """

    name: str = "group128_quant"
    theoretical_complexity: str = "O(n)"
    granularity: str = "group_128"

    def __init__(self, group_size: int = 128) -> None:
        """``group_size``: số trọng số của một nhóm."""
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)

    def select(self, request: ThresholdRequest) -> float:
        """Trung bình ngưỡng của các nhóm, chỉ để báo cáo; ``quantize`` luôn dùng ngưỡng riêng của từng nhóm."""
        return ops_for(request.values).group_max_abs_mean(request.values, self.group_size)

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Lượng tử ``request.values`` theo từng nhóm."""
        result, _ = quantize_groupwise(request.values, request.bits, self.group_size)
        return result

    def __repr__(self) -> str:
        """Tên lớp và cỡ nhóm."""
        return f"Group128Quant(group_size={self.group_size})"
