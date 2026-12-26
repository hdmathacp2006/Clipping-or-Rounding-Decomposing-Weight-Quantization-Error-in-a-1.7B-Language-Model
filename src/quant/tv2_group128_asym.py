"""Phương án của ThanhVien2 (Quang Nhật): Group128Asym, mỗi nhóm 128 trọng số một scale và một zero-point.

Phụ trách: TV2.
"""
from __future__ import annotations

from typing import Any

from src.quant.ops import ops_for
from src.quant.quantize import QuantResult, quantize_groupwise_asym
from src.quant.strategy import ClipStrategy, ThresholdRequest


class Group128Asym(ClipStrategy):
    """Lượng tử bất đối xứng theo nhóm.

    So với Group128, nó dùng hết ``2^b`` mức (15 khoảng thay vì 14 ở INT4) và không phí mức khi nhóm lệch tâm. Zero-point nguyên giữ số
    0 chính xác; giá phải trả là 8 bit mỗi nhóm.
    """

    name: str = "group128_asym"
    theoretical_complexity: str = "O(n)"
    granularity: str = "group_128"

    def __init__(self, group_size: int = 128) -> None:
        """``group_size``: số trọng số của một nhóm."""
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)

    def select(self, request: ThresholdRequest) -> float:
        """Trung bình nửa khoảng của các nhóm (khoảng luôn chứa 0); chỉ để báo cáo."""
        return ops_for(request.values).group_half_range_mean(request.values, self.group_size)

    def quantize_for_storage(
        self, request: ThresholdRequest
    ) -> tuple[QuantResult, Any, Any]:
        """``(kết quả, scales, zero_points)``: đủ để ghi checkpoint."""
        return quantize_groupwise_asym(request.values, request.bits, self.group_size)

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Lượng tử ``request.values`` theo từng nhóm."""
        result, _, _ = self.quantize_for_storage(request)
        return result

    def __repr__(self) -> str:
        """Tên lớp và cỡ nhóm."""
        return f"Group128Asym(group_size={self.group_size})"
