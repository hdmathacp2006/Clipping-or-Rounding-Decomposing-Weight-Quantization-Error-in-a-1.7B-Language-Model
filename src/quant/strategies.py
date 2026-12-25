"""Danh sách bốn phương án của đồ án, mỗi thành viên một tệp.

    tv1_minmax.py         MinMax        ThanhVien1
    tv2_group128_asym.py  Group128Asym  ThanhVien2
    tv3_sinq.py           Sinq128       ThanhVien3
    tv4_group128.py       Group128Quant ThanhVien4
"""
from __future__ import annotations

from typing import Any

from src.quant.strategy import ClipStrategy, ThresholdRequest
from src.quant.tv1_minmax import MinMax
from src.quant.tv2_group128_asym import Group128Asym
from src.quant.tv3_sinq import Sinq128, SinqSettings
from src.quant.tv4_group128 import Group128Quant


__all__ = [
    "ClipStrategy",
    "Group128Asym",
    "Group128Quant",
    "MinMax",
    "ROWWISE_NAMES",
    "STRATEGY_NAMES",
    "Sinq128",
    "ThresholdRequest",
    "build_all_strategies",
    "build_rowwise_strategies",
]
STRATEGY_NAMES: tuple[str, ...] = (MinMax.name, Group128Quant.name, Group128Asym.name, Sinq128.name)
# Các phương án không cần trọn cột, nên khối 32 hàng và mẫu cách quãng đo chúng đúng.
ROWWISE_NAMES: tuple[str, ...] = tuple(name for name in STRATEGY_NAMES if name != Sinq128.name)


def build_all_strategies(quant_cfg: dict[str, Any]) -> dict[str, ClipStrategy]:
    """``{tên phương án: đối tượng}`` của cả bốn phương án, dựng từ mục ``quantization``."""
    group_size = int(quant_cfg.get("group_size", 128))
    return {
        MinMax.name: MinMax(),
        Group128Quant.name: Group128Quant(group_size=group_size),
        Group128Asym.name: Group128Asym(group_size=group_size),
        Sinq128.name: Sinq128(group_size=group_size, settings=SinqSettings(**quant_cfg.get("sinq", {}))),
    }


def build_rowwise_strategies(quant_cfg: dict[str, Any]) -> dict[str, ClipStrategy]:
    """Ba phương án đo được trên mẫu không đủ cột (tất cả trừ SINQ128)."""
    return {name: s for name, s in build_all_strategies(quant_cfg).items() if name in ROWWISE_NAMES}
