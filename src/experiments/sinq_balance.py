"""Cân bằng hàng và cột làm MSE trọng số giảm ở mảnh nào, và đặc tính nào của mảnh báo trước điều đó?

Đầu vào: ``data/tiles`` và ``data/tiles_holdout``.
Đầu ra: ``results/a3/tiles_methods.csv``, ``sinq_traits.csv``, ``sinq_rule.csv``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only sinq_balance``
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.scoring import spearman, winners
from src.experiments.tiles import parallel, settings_of
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.quant.tv3_sinq import balance, balanced, quantize_sinq, to_tiles
from src.core.io import save_tables
from src.experiments.block_data import load_blocks


def _row_kurtosis(matrix: np.ndarray) -> float:
    """Trung bình kurtosis của các hàng."""
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    return float(np.mean((centred**4).mean(axis=1) / (centred**2).mean(axis=1) ** 2 - 3))


def extreme_share(matrix: np.ndarray, columns: int) -> float:
    """Tỉ lệ max và min của các hàng nằm trong ``columns`` cột có độ lệch chuẩn lớn nhất.

    SINQ chọn scale cột theo độ lệch chuẩn, còn bước của một nhóm do hai cực trị của nó quyết định. Scale cột chỉ thu nhỏ được bước khi
    những cột bị chia đúng là những cột giữ cực trị.
    """
    wide = np.argsort(matrix.std(axis=0, ddof=1))[-columns:]
    return float(np.isin(np.concatenate([matrix.argmax(axis=1), matrix.argmin(axis=1)]), wide).mean())


def step_ratio(found_scales: tuple[np.ndarray, np.ndarray], asym_scales: np.ndarray) -> float:
    """ρ = MSE_SINQ / MSE_Asym dự đoán chỉ từ bước lượng tử, coi phương sai làm tròn là ``bước² / 12`` ở cả hai bên."""
    row, col = found_scales
    return float((row**2).mean() * (col**2).mean() / (asym_scales**2).mean())


def _trace_tile(job) -> list[dict]:
    """Mọi số đo của một mảnh ở một số bit."""
    set_name, meta, values, bit_list, group, settings, tolerance, top = job
    matrix = values.reshape(meta["rows"], -1)
    found = balance(to_tiles(matrix, group), settings)
    scaled, _ = balanced(matrix, found, group)
    column, row = matrix.std(axis=0, ddof=1), matrix.std(axis=1, ddof=1)
    rows = []
    for bits in bit_list:
        asym, asym_scales, _ = quantize_groupwise_asym(values, bits, group)
        sinq = quantize_sinq(matrix, bits, group, found=found)
        mse = {"minmax": quantize_tensor(values, bits, float(np.abs(values).max())).breakdown.mse_total,
               "group128_quant": quantize_groupwise_numpy(values, bits, group)[0].breakdown.mse_total,
               "group128_asym": asym.breakdown.mse_total, "sinq128": sinq.result.breakdown.mse_total}
        rows.append(dict(tile_set=set_name, tensor=meta["tensor"], layer=meta["layer"], projection=meta["projection"],
                         bits=bits, n=values.size, rows=meta["rows"], sigma=float(values.std()),
                         max_abs_over_sigma=float(np.abs(values).max() / values.std()),
                         extreme_share=extreme_share(matrix, top),
                         column_ratio=float(column.max() / column.min()), row_ratio=float(row.max() / row.min()),
                         imbalance_before=float(found.initial[0]), imbalance_after=float(found.best[0]),
                         chosen_round=int(found.chosen[0]), t_max_over_min=float(found.col.max() / found.col.min()),
                         row_kurtosis_before=_row_kurtosis(matrix), row_kurtosis_after=_row_kurtosis(scaled),
                         **{f"mse_{name}": value for name, value in mse.items()},
                         sinq_over_asym=mse["sinq128"] / mse["group128_asym"],
                         predicted_sinq_over_asym=step_ratio((sinq.row_scales, sinq.col_scales), asym_scales),
                         winners="+".join(sorted(winners(mse, tolerance)))))
    return rows


def balance_study(config: Config, sets: dict[str, list]) -> list[dict]:
    """Độ mất cân bằng trước và sau, vòng được giữ, và MSE ở P100 của bốn phương án trên mọi mảnh."""
    quant, tolerance = config["quantization"], float(config["holdout"]["tie_tolerance"])
    jobs = [(name, meta, values, quant["bits"], quant["group_size"], settings_of(config), tolerance,
             config["a3"]["sinq_traits"]["top_columns"])
            for name, tiles in sets.items() for meta, values in tiles]
    return [row for rows in parallel(_trace_tile, jobs, config["a3"]["tile_grid"]["workers"]) for row in rows]


def trait_study(config: Config, trace: list[dict]) -> tuple[list[dict], list[dict]]:
    """Đặc tính nào của mảnh cho biết cân bằng có làm giảm MSE INT4 không?

    Đây là phân tích thăm dò: ``extreme_share`` được chọn sau khi đã thấy MSE của cả hai bộ. ``sinq_rule`` chọn ngưỡng trên ``tiles`` rồi đếm
    số lần đúng trên ``tiles_holdout``; bản thân đặc tính vẫn cần một bộ dữ liệu chưa ai xem.
    """
    analysis = config["analysis"]
    rows = [r for r in trace if r["bits"] == config["a3"]["decision_bits"]]
    alpha, rng = (1 - analysis["confidence"]) / 2, np.random.default_rng(analysis["bootstrap_seed"])
    correlations = []
    for trait in ("extreme_share", "column_ratio", "imbalance_before", "predicted_sinq_over_asym"):
        for name in ("tiles", "tiles_holdout", "both"):
            part = [r for r in rows if name in (r["tile_set"], "both")]
            x, y = (np.array([r[key] for r in part]) for key in (trait, "sinq_over_asym"))
            picks = rng.integers(x.size, size=(analysis["bootstrap_samples"], x.size))
            low, high = np.nanquantile([spearman(x[i], y[i]) for i in picks], [alpha, 1 - alpha])
            correlations.append(dict(trait=trait, tile_set=name, tiles=x.size, spearman=spearman(x, y),
                                     ci_low=float(low), ci_high=float(high)))
    hits = lambda part, cut: sum((r["extreme_share"] >= cut) == (r["sinq_over_asym"] < 1) for r in part)
    fit, test = ([r for r in rows if r["tile_set"] == name] for name in ("tiles", "tiles_holdout"))
    cut = max(sorted(r["extreme_share"] for r in fit), key=lambda c: hits(fit, c))
    rule = [dict(role=role, tile_set=part[0]["tile_set"], cut=cut, tiles=len(part), correct=hits(part, cut),
                 sinq_lower=sum(r["sinq_over_asym"] < 1 for r in part)) for role, part in (("fit", fit), ("test", test))]
    return correlations, rule


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``tiles_methods.csv``, ``sinq_traits.csv`` và ``sinq_rule.csv``; trả số đo của 42 mảnh."""
    trace = balance_study(config, {name: load_blocks(config, name) for name in ("tiles", "tiles_holdout")})
    traits, rule = trait_study(config, trace)
    save_tables(config.path("results") / "a3", {"tiles_methods": trace, "sinq_traits": traits, "sinq_rule": rule})
    return {"trace": trace}
