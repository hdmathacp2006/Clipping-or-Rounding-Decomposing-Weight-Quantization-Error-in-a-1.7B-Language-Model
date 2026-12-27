"""Kết quả chính: MSE cắt, làm tròn và tổng của bốn phương án theo ngưỡng cắt, trên 21 mảnh đủ hàng của Qwen.

Đầu vào: ``data/tiles`` (mảnh ``N x 128``: mọi hàng, 128 cột kề nhau, để SINQ cân bằng được cột).
Đầu ra: ``results/a3/tiles_sweep.csv``, ``tiles_minima.csv``, ``tiles_summary.csv``, ``tiles_curve_bands.csv``, ``tiles_threshold_curves.png``;
``tiles_identity_bound.csv`` kiểm từng phép đo với cận sai số làm tròn FP64.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only tiles``
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Iterable

import numpy as np

from src.core.config import Config
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.quant.tv3_sinq import SinqSettings, balance, quantize_sinq, to_tiles
from src.core.io import save_tables
from src.experiments.block_data import load_blocks
from src.experiments.curve_bands import curve_bands, plot_bands, sigmas
from src.experiments.rounding_bounds import tile_identity


GRANULARITY = {"tensor": "minmax", "group": "group128_quant", "group_asym": "group128_asym", "sinq": "sinq128"}


def settings_of(config: Config) -> SinqSettings:
    """Hằng số cân bằng của SINQ lấy từ cấu hình."""
    return SinqSettings(**config["quantization"]["sinq"])


def parallel(function: Callable, jobs: Iterable[Any], workers: int) -> list[Any]:
    """Chạy ``function`` trên nhiều tiến trình, trả kết quả theo thứ tự việc nên không phụ thuộc số tiến trình."""
    with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1)) as pool:
        return list(pool.map(function, jobs))


def grids(config: Config) -> dict[int, list[float]]:
    """Các phân vị theo số bit: vài điểm thưa để thấy hình dạng, rồi lưới dày quanh cực tiểu."""
    study = config["a3"]["tile_grid"]
    out = {}
    for bits, (low, high, step) in study["dense"].items():
        dense = [round(low + i * step, 10) for i in range(int(round((high - low) / step)) + 1)]
        out[bits] = sorted({p for p in study["coarse"] if p < low} | set(dense))
    return out


def _sweep_tile(job) -> list[dict]:
    """Mọi phân vị của một mảnh ở một số bit."""
    meta, values, grid, group, settings = job
    matrix = values.reshape(meta["rows"], -1)
    magnitude = np.abs(values)
    found = balance(to_tiles(matrix, group), settings)
    rows = []
    for bits, percentiles in grid.items():
        thresholds = np.quantile(magnitude, percentiles)
        # đúng các ngưỡng mà quantize_groupwise_numpy tự tính, nhưng chỉ sắp xếp một lần cho cả lưới
        group_thresholds = np.quantile(magnitude.reshape(-1, group), percentiles, axis=1)
        for percentile, threshold, per_group in zip(percentiles, thresholds, group_thresholds, strict=True):
            measured = {
                "tensor": quantize_tensor(values, bits, float(threshold)),
                "group": quantize_groupwise_numpy(values, bits, group, thresholds=per_group)[0],
                "group_asym": quantize_groupwise_asym(values, bits, group, percentile=percentile)[0],
                "sinq": quantize_sinq(matrix, bits, group, percentile=percentile, found=found).result}
            rows += [dict(tensor=meta["tensor"], layer=meta["layer"], projection=meta["projection"], bits=bits,
                          granularity=name, percentile=percentile, **result.breakdown.to_row())
                     for name, result in measured.items()]
    return rows


def threshold_curves(config: Config, tiles) -> list[dict]:
    """MSE cắt, làm tròn và tổng của bốn phương án ở mọi phân vị của mọi mảnh."""
    group, settings = config["quantization"]["group_size"], settings_of(config)
    jobs = [(meta, values, grids(config), group, settings) for meta, values in tiles]
    return [row for rows in parallel(_sweep_tile, jobs, config["a3"]["tile_grid"]["workers"]) for row in rows]


def tile_minima(curves: list[dict]) -> list[dict]:
    """Cực tiểu của từng mảnh, phần làm tròn tại đó, mức lợi so với P100 và đoạn phẳng quanh cực tiểu."""
    grouped: dict[tuple, list[dict]] = {}
    for row in curves:
        grouped.setdefault((row["bits"], row["granularity"], row["tensor"]), []).append(row)
    out = []
    for rows in grouped.values():
        rows = sorted(rows, key=lambda r: r["percentile"])
        totals = np.array([r["mse_total"] for r in rows])
        best = int(totals.argmin())
        flat = np.flatnonzero(totals <= 1.01 * totals[best])
        out.append(dict(rows[best], round_share=rows[best]["mse_round"] / totals[best],
                        gain_over_p100=1 - totals[best] / totals[-1],
                        within_1pct_low=rows[flat[0]]["percentile"], within_1pct_high=rows[flat[-1]]["percentile"]))
    return out


def minima_summary(config: Config, minima: list[dict]) -> list[dict]:
    """Phân vị tối ưu trung vị của 21 mảnh với hai CI: bốc lại mảnh, và bốc lại ba tầng.

    Các mảnh cùng tầng không độc lập; khoảng thứ hai chỉ có ba tầng nên thô, nhưng không giấu điều đó.
    """
    analysis = config["analysis"]
    alpha, draws = (1 - analysis["confidence"]) / 2, analysis["bootstrap_samples"]
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    out = []
    for bits, granularity in dict.fromkeys((r["bits"], r["granularity"]) for r in minima):
        rows = [r for r in minima if (r["bits"], r["granularity"]) == (bits, granularity)]
        p = np.array([r["percentile"] for r in rows])
        layers = [np.array([r["percentile"] for r in rows if r["layer"] == k]) for k in sorted({r["layer"] for r in rows})]
        by_tile = np.median(rng.choice(p, size=(draws, p.size)), axis=1)
        by_layer = [np.median(np.concatenate([layers[i] for i in pick]))
                    for pick in rng.integers(len(layers), size=(draws, len(layers)))]
        (low, high), (layer_low, layer_high) = (np.quantile(d, [alpha, 1 - alpha]) for d in (by_tile, by_layer))
        median = lambda key: float(np.median([r[key] for r in rows]))
        out.append(dict(bits=bits, granularity=granularity, method=GRANULARITY[granularity], tensors=p.size,
                        median_p=float(np.median(p)), ci_low=float(low), ci_high=float(high),
                        layer_ci_low=float(layer_low), layer_ci_high=float(layer_high), min_p=float(p.min()),
                        max_p=float(p.max()), median_round_share=median("round_share"),
                        median_gain_over_p100=median("gain_over_p100"), median_flat_low=median("within_1pct_low"),
                        median_flat_high=median("within_1pct_high")))
    return out


def run(config: Config) -> dict[str, list[dict]]:
    """Kết quả chính: ghi ``results/a3/tiles_*.csv`` và hình đường cong ngưỡng; trả đường cong và cực tiểu."""
    folder = config.path("results") / "a3"
    tiles = load_blocks(config, "tiles")
    curves = threshold_curves(config, tiles)
    minima = tile_minima(curves)
    bands = list(curve_bands(curves, sigmas(tiles)))
    rms = {meta["tensor"]: float(np.sqrt(np.mean(values**2))) for meta, values in tiles}
    save_tables(folder, {"tiles_sweep": curves, "tiles_minima": minima, "tiles_summary": minima_summary(config, minima),
                         "tiles_curve_bands": bands, "tiles_identity_bound": tile_identity(curves, rms)})
    plot_bands(folder / "tiles_threshold_curves.png", bands, minima)
    return {"curves": curves, "minima": minima}
