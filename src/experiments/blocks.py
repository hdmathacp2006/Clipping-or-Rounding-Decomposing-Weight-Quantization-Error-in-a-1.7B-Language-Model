"""Ngưỡng tối ưu của ba phương án không cần đủ cột nằm ở đâu trên 21 khối 32 hàng?

Đầu vào: ``data/blocks``; ``results/a3/percentile_sweep.csv`` của thí nghiệm ``fixture`` (để kiểm cận của đồng nhất thức MSE).
Đầu ra: ``results/a3/blocks_*.csv``, ``identity_bound.csv``.
Phụ trách: TV4.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only blocks``

Khối giữ hàng có trọng số lớn nhất nên đuôi hơi dày hơn cả ma trận. SINQ128 không đo ở đây vì nó cần đủ cột: xem ``tiles.py``.
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.core.io import read_csv_rows, save_tables
from src.experiments.block_data import load_blocks
from src.experiments.curve_bands import curve_bands, sigmas
from src.experiments.rounding_bounds import identity_bounds


def block_curves(config: Config, blocks):
    """MSE cắt, làm tròn và tổng của từng khối, số bit, phân vị và kiểu chia nhóm."""
    q = config["quantization"]
    grid = sorted(set(q["percentiles"] + config["a3"]["refinement_percentiles"]))
    for meta, values in blocks:
        for bits in q["bits"]:
            for percentile in grid:
                threshold = float(np.quantile(np.abs(values), percentile))
                measured = {
                    "tensor": quantize_tensor(values, bits, threshold),
                    "group": quantize_groupwise_numpy(values, bits, q["group_size"], percentile=percentile)[0],
                    "group_asym": quantize_groupwise_asym(values, bits, q["group_size"], percentile=percentile)[0],
                }
                for granularity, result in measured.items():
                    yield dict(tensor=meta["tensor"], layer=meta["layer"], projection=meta["projection"],
                               bits=bits, granularity=granularity, percentile=percentile,
                               **result.breakdown.to_row())


def block_minima(curves):
    """Phân vị có MSE tổng thấp nhất của từng khối, kèm phần làm tròn tại đó."""
    best = {}
    for row in curves:
        key = (row["tensor"], row["bits"], row["granularity"])
        if key not in best or row["mse_total"] < best[key]["mse_total"]:
            best[key] = row
    for row in best.values():
        yield dict(row, round_share=row["mse_round"] / row["mse_total"])


def minima_summary(config: Config, minima):
    """Trung vị và độ tản của phân vị tối ưu, CI bootstrap theo tensor."""
    analysis = config["analysis"]
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    alpha = (1 - analysis["confidence"]) / 2
    keys = sorted({(r["bits"], r["granularity"]) for r in minima})
    for bits, granularity in keys:
        rows = [r for r in minima if (r["bits"], r["granularity"]) == (bits, granularity)]
        p = np.array([r["percentile"] for r in rows])
        draws = np.median(rng.choice(p, size=(analysis["bootstrap_samples"], p.size)), axis=1)
        low, high = np.quantile(draws, [alpha, 1 - alpha])
        lowest, highest = rows[int(p.argmin())], rows[int(p.argmax())]
        yield dict(bits=bits, granularity=granularity, tensors=p.size, median_p=float(np.median(p)),
                   ci_low=float(low), ci_high=float(high), min_p=float(p.min()), max_p=float(p.max()),
                   lowest_tensor=lowest["tensor"], highest_tensor=highest["tensor"],
                   median_round_share=float(np.median([r["round_share"] for r in rows])),
                   share_p100=float(np.mean(p == 1.0)))


def block_traits(config: Config, blocks):
    """Biên độ, kurtosis và mật độ ngoại lai pG của từng khối: các trục của bảng quyết định."""
    from src.experiments.fixture import tensor_traits

    for meta, values in blocks:
        sigma = float(values.std())
        traits = tensor_traits(meta["tensor"], values, config["quantization"]["group_size"],
                               config["a3"]["reversal_severities"])
        yield dict(tensor=meta["tensor"], block_size=values.size, first_row=meta["first_row"],
                   block_max_abs_over_sigma=float(np.abs(values).max()) / sigma,
                   tensor_max_abs_over_sigma=meta["tensor_max_abs_over_sigma"],
                   block_keeps_tensor_max=bool(np.isclose(np.abs(values).max(), meta["tensor_max_abs"])),
                   kurtosis=traits["kurtosis"],
                   **{k: v for k, v in traits.items() if k.startswith(("fraction_ge", "pG_ge"))})


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi các bảng ``results/a3/blocks_*.csv`` và cận của đồng nhất thức MSE; trả đường cong và cực tiểu."""
    folder = config.path("results") / "a3"
    blocks = load_blocks(config)
    curves = list(block_curves(config, blocks))
    minima = list(block_minima(curves))
    fixture_curves = read_csv_rows(folder / "percentile_sweep.csv")
    save_tables(folder, {
        "blocks_sweep": curves, "blocks_minima": minima, "blocks_summary": list(minima_summary(config, minima)),
        "blocks_traits": list(block_traits(config, blocks)), "blocks_curve_bands": list(curve_bands(curves, sigmas(blocks))),
        "identity_bound": list(identity_bounds({"fixture": fixture_curves, "blocks": curves}))})
    return {"curves": curves, "minima": minima}
