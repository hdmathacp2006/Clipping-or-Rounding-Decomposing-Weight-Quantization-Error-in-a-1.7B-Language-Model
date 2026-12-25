"""Sai số dấu phẩy động có đủ nhỏ để tin đồng nhất thức MSE và bước khôi phục FP32 không?

Đầu vào: ``data/blocks``. Đầu ra: ``results/a3/fp32_dequant_bound.csv``.
Phụ trách: TV1.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only rounding_bounds``
"""
from __future__ import annotations

import math

import numpy as np

from src.core.config import Config
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.core.io import save_table
from src.experiments.block_data import load_blocks


U64 = 2.0**-53  # đơn vị làm tròn của FP64
U32 = 2.0**-24  # đơn vị làm tròn của FP32


def gamma(n: int, u: float = U64) -> float:
    """``gamma_n = n·u / (1 - n·u)`` của Higham: cận sai số tương đối của một tổng n số."""
    return n * u / (1 - n * u)


def identity_bound(row: dict) -> float:
    """Cận trên của ``|mse_total - (mse_clip + mse_round + mse_cross)|`` khi chỉ có sai số làm tròn FP64.

    Mỗi tổng có n số hạng; tạo ``e = a - b`` rồi ``e²`` thêm tối đa 3 lần làm tròn, phép chia và cộng cuối thêm 5, nên mỗi MSE lệch giá trị
    đúng không quá ``gamma_{n+10}``. Giá trị đúng thỏa đồng nhất thức, do đó phần dư không vượt ``gamma_{n+10}`` lần tổng các độ lớn, với
    ``|mse_cross| <= 2·sqrt(mse_clip·mse_round)`` (Cauchy–Schwarz).
    """
    clip, rnd = float(row["mse_clip"]), float(row["mse_round"])
    magnitude = float(row["mse_total"]) + clip + rnd + 2 * math.sqrt(clip * rnd)
    return gamma(int(row["n"]) + 10) * magnitude


def identity_bounds(sources: dict[str, list[dict]]):
    """Phần dư của đồng nhất thức đặt cạnh cận của nó, cho mọi dòng của các bảng quét."""
    for source, rows in sources.items():
        for row in rows:
            bound = identity_bound(row)
            residual = float(row["identity_residual"])
            yield dict(source=source, case=row.get("case", row.get("tensor", "")), bits=int(row["bits"]),
                       granularity=row["granularity"], percentile=float(row["percentile"]), n=int(row["n"]),
                       identity_residual=residual, bound=bound, residual_over_bound=residual / bound if bound else 0.0)


def fp32_dequant_bounds(config: Config, blocks):
    """Mô hình khôi phục ``ŵ`` bằng FP32 còn MSE đo trên ``ŵ`` FP64: kiểm ``|ŵ32 - ŵ64| <= (2u + u²)·|ŵ64|``.

    ``(code - z)`` chính xác ở FP32; đổi scale sang FP32 và phép nhân mỗi việc làm tròn một lần, nên sai số tương đối không quá
    ``(1 + u)² - 1 = 2u + u²``.
    """
    group = config["quantization"]["group_size"]
    factor = 2 * U32 + U32**2
    for meta, values in blocks:
        for bits in config["quantization"]["bits"]:
            minmax = quantize_tensor(values, bits, float(np.max(np.abs(values))))
            sym, sym_scales = quantize_groupwise_numpy(values, bits, group)
            asym, asym_scales, zps = quantize_groupwise_asym(values, bits, group)
            restored32 = {
                "tensor": minmax.codes.astype(np.float32) * np.float32(minmax.scale),
                "group": (sym.codes.astype(np.float32).reshape(-1, group)
                          * sym_scales.astype(np.float32)[:, None]).ravel(),
                "group_asym": ((asym.codes.astype(np.float32).reshape(-1, group) - zps.astype(np.float32)[:, None])
                               * asym_scales.astype(np.float32)[:, None]).ravel(),
            }
            for granularity, result in (("tensor", minmax), ("group", sym), ("group_asym", asym)):
                r64 = np.asarray(result.restored, dtype=np.float64).ravel()
                r32 = restored32[granularity].astype(np.float64)
                diff = np.abs(r32 - r64)
                bound = factor * np.abs(r64)
                mse64 = float(np.mean((values - r64) ** 2))
                mse32 = float(np.mean((values - r32) ** 2))
                yield dict(tensor=meta["tensor"], bits=bits, granularity=granularity, n=values.size,
                           max_abs_diff=float(diff.max()), max_diff_over_bound=float(np.max(diff / np.where(bound > 0, bound, 1))),
                           violations=int(np.count_nonzero(diff > bound)), mse_fp64=mse64, mse_fp32=mse32,
                           mse_relative_change=abs(mse32 - mse64) / mse64)


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/a3/fp32_dequant_bound.csv``: khôi phục bằng FP32 so với cận 2u + u²."""
    rows = list(fp32_dequant_bounds(config, load_blocks(config)))
    save_table(config.path("results") / "a3" / "fp32_dequant_bound.csv", rows)
    return {}
