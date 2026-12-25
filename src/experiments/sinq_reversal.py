"""Thí nghiệm nghịch của TV3: khi nào SINQ128 thua Group128Asym?

Đầu vào: mảnh tổng hợp có seed. Đầu ra: ``results/a3/sinq_reversal_runs.csv``, ``sinq_reversal.csv``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only sinq_reversal``
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.uncertainty import interval
from src.experiments.sinq_balance import step_ratio
from src.experiments.tiles import parallel, settings_of
from src.quant.quantize import quantize_groupwise_asym
from src.quant.tv3_sinq import quantize_sinq
from src.core.io import save_tables


def spiked_tile(seed: int, shape, wide_columns: int, wide_scale: float, amplitude: float) -> np.ndarray:
    """Mảnh mà cột σ lớn và cực trị nằm ở những cột khác nhau.

    ``wide_columns`` cột có phân bố đều, độ lệch chuẩn ``wide_scale`` (đuôi ngắn); các cột còn lại là N(0, 1) và mỗi hàng có một trọng số
    ``amplitude``·σ. Cân bằng chỉ chia các cột rộng, nên đỉnh nhọn vẫn quyết định bước.
    """
    rng = np.random.default_rng(seed)
    tile = rng.normal(size=shape)
    tile[:, :wide_columns] = wide_scale * np.sqrt(3) * rng.uniform(-1, 1, (shape[0], wide_columns))
    places, signs = rng.integers(wide_columns, shape[1], shape[0]), rng.choice([-1.0, 1.0], shape[0])
    if amplitude:
        tile[np.arange(shape[0]), places] = signs * amplitude
    return tile


def synthetic_tile(seed: int, shape, column_ratio: float, amplitude: float, outliers: int) -> np.ndarray:
    """Mảnh Gauss có scale cột trải ``column_ratio`` lần và chứa ``outliers`` trọng số ``amplitude``·σ.

    Vị trí, dấu và thứ tự cột chỉ phụ thuộc seed, nên mọi mức của cùng một seed là ghép cặp.
    """
    rng = np.random.default_rng(seed)
    tile = rng.normal(size=shape) * np.geomspace(1 / column_ratio, 1, shape[1])[rng.permutation(shape[1])]
    places, signs = rng.choice(tile.size, outliers, replace=False), rng.choice([-1.0, 1.0], outliers)
    if amplitude:
        tile.ravel()[places] = signs * amplitude
    return tile


def _synthetic_job(job) -> list[dict]:
    """MSE của SINQ128 và Group128Asym trên một mảnh tổng hợp."""
    seed, study, bits, group, settings = job
    points = [("column_ratio", ratio, 0.0) for ratio in study["column_ratios"]]
    points += [("outlier", 1.0, amplitude) for amplitude in study["amplitudes"]]
    points += [("spike", study["wide_scale"], amplitude) for amplitude in study["spike_amplitudes"]]
    rows = []
    for axis, ratio, amplitude in points:
        if axis == "spike":
            tile = spiked_tile(seed, study["shape"], study["wide_columns"], ratio, amplitude)
        else:
            tile = synthetic_tile(seed, study["shape"], ratio, amplitude, study["outliers"])
        sinq = quantize_sinq(tile, bits, group, settings=settings)
        asym, asym_scales, _ = quantize_groupwise_asym(tile, bits, group)
        rows.append(dict(seed=seed, axis=axis, column_ratio=ratio, amplitude=amplitude,
                         mse_asym=asym.breakdown.mse_total, mse_sinq=sinq.result.breakdown.mse_total,
                         predicted_sinq_over_asym=step_ratio((sinq.row_scales, sinq.col_scales), asym_scales),
                         imbalance_before=float(sinq.balance.initial[0]), imbalance_after=float(sinq.balance.best[0]),
                         chosen_round=int(sinq.balance.chosen[0])))
    return rows


def counter_experiment(config: Config) -> tuple[list[dict], list[dict]]:
    """Đổi từng đặc tính một, ghép cặp theo seed: từng lượt chạy và bản tóm tắt có CI.

    ``column_ratio`` và ``outlier`` đã công bố trong ``report/du_doan_sinq.md`` (S6). ``spike`` thêm sau, khi các mảnh thật đã gợi ra
    ``extreme_share``: đó là lời giải thích, không phải dự đoán được xác nhận.
    """
    study, analysis = config["a3"]["sinq_reversal"], config["analysis"]
    jobs = [(seed, study, config["a3"]["decision_bits"], config["quantization"]["group_size"], settings_of(config))
            for seed in range(study["first_seed"], study["first_seed"] + study["seeds"])]
    runs = [row for rows in parallel(_synthetic_job, jobs, config["a3"]["tile_grid"]["workers"]) for row in rows]
    summary = []
    for axis, ratio, amplitude in dict.fromkeys((r["axis"], r["column_ratio"], r["amplitude"]) for r in runs):
        rows = [r for r in runs if (r["axis"], r["column_ratio"], r["amplitude"]) == (axis, ratio, amplitude)]
        delta = np.array([r["mse_sinq"] - r["mse_asym"] for r in rows])
        point, low, high = interval(delta, np.ones(delta.size), analysis, np.random.default_rng(analysis["bootstrap_seed"]))
        median = lambda key: float(np.median([r[key] for r in rows]))
        summary.append(dict(axis=axis, column_ratio=ratio, amplitude=amplitude, seeds=delta.size,
                            mean_mse_asym=float(np.mean([r["mse_asym"] for r in rows])), delta_mse=point,
                            ci_low=low, ci_high=high, relative_change=point / float(np.mean([r["mse_asym"] for r in rows])),
                            predicted_change=median("predicted_sinq_over_asym") - 1,
                            median_imbalance_before=median("imbalance_before"),
                            median_imbalance_after=median("imbalance_after"), median_round=median("chosen_round"),
                            winner="sinq128" if high < 0 else "group128_asym" if low > 0 else "uncertain"))
    return runs, summary


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/a3/sinq_reversal_runs.csv`` (từng seed) và ``sinq_reversal.csv`` (tóm tắt)."""
    runs, summary = counter_experiment(config)
    save_tables(config.path("results") / "a3", {"sinq_reversal_runs": runs, "sinq_reversal": summary})
    return {"summary": summary}
