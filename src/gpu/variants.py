"""Trọng số khôi phục của bốn phương án, với ngưỡng, lưới hoặc scale cột do thí nghiệm GPU chỉ định."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.core.config import Config
from src.quant.quantize import abs_quantile, quantize_groupwise, quantize_groupwise_asym, quantize_tensor
from src.quant.tv3_sinq import Balance, SinqSettings, balance, quantize_sinq, to_tiles

GROUP_METHODS = ("group128_quant", "group128_asym", "sinq128")


def restore(config: Config, method: str, values: Any, bits: int, percentile: float = 1.0, factors: Any | None = None,
            found: Balance | None = None) -> Any:
    """Trọng số khôi phục của ``method`` trên một ma trận.

    ``factors``: hệ số nhân bước của từng nhóm, cần P100; riêng MinMax nhận một hệ số cho cả ma trận, ở phân vị bất kỳ; ``found``: scale hàng và cột có sẵn cho SINQ128. Bỏ trống cả hai thì đây
    đúng là phương án gốc.
    """
    quant = config["quantization"]
    group = int(quant["group_size"])
    if method == "minmax":
        factor = 1.0 if factors is None else float(factors[0])
        return quantize_tensor(values, bits, factor * abs_quantile(values, percentile)).restored
    if method == "group128_quant":
        if factors is None:
            return quantize_groupwise(values, bits, group, percentile=percentile)[0].restored
        peak = abs(values.reshape(-1, group))
        peak = peak.max(axis=1) if isinstance(values, np.ndarray) else peak.amax(dim=1)
        return quantize_groupwise(values, bits, group, thresholds=peak * factors)[0].restored
    if method == "group128_asym":
        return quantize_groupwise_asym(values, bits, group, percentile=percentile, step_factors=factors)[0].restored
    if method == "sinq128":
        return quantize_sinq(values, bits, group, percentile=percentile, settings=SinqSettings(**quant["sinq"]), found=found,
                             step_factors=factors).result.restored
    raise ValueError(f"Unknown method {method}")


def balance_of(config: Config, values: Any) -> Balance:
    """Scale hàng và cột mà SINQ128 tìm được cho một ma trận."""
    quant = config["quantization"]
    return balance(to_tiles(values, int(quant["group_size"])), SinqSettings(**quant["sinq"]))


def tile_orders(tiles: int, group: int, seed: int, index: int) -> np.ndarray:
    """Mỗi mảnh một hoán vị của ``group`` cột, dạng ``(tiles, group)``; chỉ phụ thuộc seed và thứ tự ma trận."""
    return np.random.default_rng([seed, index]).permuted(np.tile(np.arange(group), (tiles, 1)), axis=1)


def permute_in_tiles(matrix: Any, orders: Any, group: int) -> Any:
    """Đảo cột của ``matrix`` trong từng mảnh ``group`` cột theo ``orders``."""
    offsets = (orders + (np.arange(len(orders)) * group)[:, None]).reshape(-1)
    if not isinstance(matrix, np.ndarray):
        import torch

        offsets = torch.as_tensor(offsets, device=matrix.device)
    return matrix[:, offsets]


def step_factors(groups: int, span: tuple[float, float], seed: int, index: int, like: Any) -> Any:
    """Hệ số bước của từng nhóm, đều trong ``span``; cùng thư viện và thiết bị với ``like``.

    Cùng seed thì ba phương án nhận cùng hệ số, nên hiệu giữa chúng là ghép cặp theo lưới.
    """
    draws = np.random.default_rng([seed, index]).uniform(*span, size=groups)
    if isinstance(like, np.ndarray):
        return draws
    import torch

    return torch.as_tensor(draws, device=like.device)
