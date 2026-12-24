"""Canonical A3 quantization strategies: abstract contract and 4-member registry.

Each team member owns one isolated module under ``src/``:
    - ``src/tv1_minmax.py``: ``MinMax`` (ThanhVien1)
    - ``src/tv2_group128_asym.py``: ``Group128Asym`` (ThanhVien2)
    - ``src/tv3_sinq.py``: ``Sinq128`` (ThanhVien3)
    - ``src/tv4_group128.py``: ``Group128Quant`` (ThanhVien4)
"""
from __future__ import annotations

from typing import Any

from src.strategy import ClipStrategy, ThresholdRequest
from src.tv1_minmax import MinMax
from src.tv2_group128_asym import Group128Asym
from src.tv3_sinq import Sinq128, SinqSettings
from src.tv4_group128 import Group128Quant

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
# Methods that never look at a whole column, so 32-row blocks and strided samples measure them correctly.
ROWWISE_NAMES: tuple[str, ...] = tuple(name for name in STRATEGY_NAMES if name != Sinq128.name)


def build_all_strategies(quant_cfg: dict[str, Any]) -> dict[str, ClipStrategy]:
    """Instantiate the four canonical A3 strategies (one per team member).

    Args:
        quant_cfg: The ``quantization`` section of ``config.yaml``.

    Returns:
        Ordered mapping from canonical method name to ``ClipStrategy`` instance.
    """
    group_size = int(quant_cfg.get("group_size", 128))
    return {
        MinMax.name: MinMax(),
        Group128Quant.name: Group128Quant(group_size=group_size),
        Group128Asym.name: Group128Asym(group_size=group_size),
        Sinq128.name: Sinq128(group_size=group_size, settings=SinqSettings(**quant_cfg.get("sinq", {}))),
    }


def build_rowwise_strategies(quant_cfg: dict[str, Any]) -> dict[str, ClipStrategy]:
    """The three methods that may be scored on samples without full columns (all but SINQ128)."""
    return {name: s for name, s in build_all_strategies(quant_cfg).items() if name in ROWWISE_NAMES}
