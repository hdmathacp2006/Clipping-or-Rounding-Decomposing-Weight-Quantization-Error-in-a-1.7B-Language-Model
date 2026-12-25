"""Đổi cỡ nhóm G thì MSE và số bit lưu trữ đổi thế nào, và lưới bất đối xứng có luôn hơn lưới đối xứng không?

Đầu vào: ``data/blocks``. Đầu ra: ``results/a3/blocks_group_grids.csv``, ``blocks_group_grid_summary.csv`` và một hình.
Phụ trách: TV4.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only group_size``
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.config import Config
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy
from src.core.io import save_tables
from src.experiments.block_data import load_blocks
from src.experiments.curve_bands import sigmas


def group_size_grids(config: Config, blocks, sigma):
    """MSE của hai lưới, tỉ số giữa chúng và số bit mỗi trọng số, theo G và từng khối."""
    for meta, values in blocks:
        for bits in config["quantization"]["bits"]:
            for g in config["a3"]["group_sizes"]:
                sym = quantize_groupwise_numpy(values, bits, g)[0].breakdown.mse_total
                asym = quantize_groupwise_asym(values, bits, g)[0].breakdown.mse_total
                yield dict(tensor=meta["tensor"], projection=meta["projection"], bits=bits, group_size=g,
                           mse_sym=sym, mse_asym=asym, asym_over_sym=asym / sym,
                           sym_bits_per_weight=bits + 32 / g, asym_bits_per_weight=bits + 40 / g,
                           sym_mse_over_var=sym / sigma[meta["tensor"]] ** 2,
                           asym_mse_over_var=asym / sigma[meta["tensor"]] ** 2)


def group_grid_summary(rows):
    """Trung vị trên 21 khối của mỗi cỡ nhóm và số bit."""
    keys = sorted({(r["bits"], r["group_size"]) for r in rows})
    for bits, g in keys:
        subset = [r for r in rows if (r["bits"], r["group_size"]) == (bits, g)]
        ratio = np.array([r["asym_over_sym"] for r in subset])
        yield dict(bits=bits, group_size=g, tensors=len(subset), sym_bits_per_weight=subset[0]["sym_bits_per_weight"],
                   asym_bits_per_weight=subset[0]["asym_bits_per_weight"],
                   median_sym_mse_over_var=float(np.median([r["sym_mse_over_var"] for r in subset])),
                   median_asym_mse_over_var=float(np.median([r["asym_mse_over_var"] for r in subset])),
                   median_asym_over_sym=float(np.median(ratio)), min_asym_over_sym=float(ratio.min()),
                   max_asym_over_sym=float(ratio.max()), asym_better_share=float(np.mean(ratio < 1)))


def plot_group_grids(path: Path, summary) -> None:
    """Đường đánh đổi số bit và MSE của hai lưới (trung vị 21 khối)."""
    from matplotlib import pyplot as plt

    bits_values = sorted({r["bits"] for r in summary})
    fig, axes = plt.subplots(1, len(bits_values), figsize=(5.2 * len(bits_values), 4), squeeze=False)
    for axis, bits in zip(axes[0], bits_values):
        rows = sorted((r for r in summary if r["bits"] == bits), key=lambda r: r["group_size"])
        for grid, label in (("sym", "Group-G symmetric"), ("asym", "Group-G asymmetric")):
            xs = [r[f"{grid}_bits_per_weight"] for r in rows]
            ys = [r[f"median_{grid}_mse_over_var"] for r in rows]
            axis.plot(xs, ys, "o-", label=label)
            for x, y, r in zip(xs, ys, rows):
                axis.annotate(f'G={r["group_size"]}', (x, y), fontsize=7, textcoords="offset points", xytext=(3, 3))
        axis.set_yscale("log")
        axis.set(xlabel="Stored bits per weight (FP32 scale, + uint8 zero-point)", ylabel="Median MSE / σ²",
                 title=f"INT{bits}, 21 contiguous blocks")
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``blocks_group_grids.csv``, bản tóm tắt và hình đánh đổi bit–MSE vào ``results/a3``."""
    folder = config.path("results") / "a3"
    blocks = load_blocks(config)
    grids = list(group_size_grids(config, blocks, sigmas(blocks)))
    summary = list(group_grid_summary(grids))
    save_tables(folder, {"blocks_group_grids": grids, "blocks_group_grid_summary": summary})
    plot_group_grids(folder / "blocks_group_size_tradeoff.png", summary)
    return {}
