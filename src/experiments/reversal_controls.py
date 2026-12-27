"""Đối chứng của các thí nghiệm nghịch: đặc tính nào làm SINQ128 thua, và điểm chuyển nằm ở đâu?

Bốn phép đo thêm ngày 27/12/2026, sau khi đã biết kết quả của ``sinq_reversal`` và ``outliers``: chúng kiểm lời giải thích, không phải
dự đoán. (1) Đỉnh cùng độ cao đặt ở cột σ nhỏ hoặc cột σ lớn; bỏ riêng scale hàng hoặc scale cột. (2) Sai số đầu ra trên mảnh thật khi
năng lượng đầu vào của cột là ``t_j^γ``. (3) Tỉ lệ nhóm có ngoại lai làm Group128 hòa vốn với MinMax, theo độ cao ngoại lai.
(4) Tỉ lệ nhóm có trọng số vượt 8σ trên mảnh thật.
Đầu vào: mảnh tổng hợp có seed và ``data/tiles``.
Đầu ra: ``results/a3/reversal_controls.csv``, ``input_power_runs.csv``, ``input_power.csv``, ``outlier_break_even.csv``, ``tiles_outlier_groups.csv``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only reversal_controls``
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from src.core.config import Config
from src.core.io import save_tables
from src.core.synthetic import SyntheticGenerator
from src.core.uncertainty import interval
from src.experiments.block_data import load_blocks
from src.experiments.sinq_balance import step_ratio
from src.experiments.sinq_reversal import spiked_tile
from src.experiments.tiles import parallel, settings_of
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.quant.tv3_sinq import balance, quantize_sinq, to_tiles


def moved_to_wide(tile: np.ndarray, quiet: np.ndarray, wide_columns: int) -> np.ndarray:
    """Chuyển đỉnh của mỗi hàng từ cột σ nhỏ sang một cột σ lớn; cột cũ lấy lại giá trị trong ``quiet`` (mảnh không đỉnh)."""
    rows, places = np.nonzero(tile != quiet)
    out = quiet.copy()
    out[rows, places % wide_columns] = tile[rows, places]
    return out


def _control_job(job) -> list[dict]:
    """MSE của SINQ128 và Group128Asym cho mọi độ cao đỉnh, hai chỗ đặt và ba cách dùng scale, ở một seed."""
    seed, study, controls, bits, group, settings = job
    make = lambda height: spiked_tile(seed, study["shape"], study["wide_columns"], study["wide_scale"], height)
    quiet, wide, rows = make(0.0), study["wide_columns"], []
    for height in controls["heights"]:
        narrow = make(float(height))
        for placement, tile in (("narrow", narrow), ("wide", moved_to_wide(narrow, quiet, wide))):
            asym, asym_scales, _ = quantize_groupwise_asym(tile, bits, group)
            found = balance(to_tiles(tile, group), settings)
            used = {"both": found}
            if placement == "narrow" and height == controls["swap_height"]:
                used |= {"row_only": replace(found, col=np.ones_like(found.col)), "col_only": replace(found, row=np.ones_like(found.row))}
            for scales, chosen in used.items():
                sinq = quantize_sinq(tile, bits, group, found=chosen)
                t = sinq.col_scales
                spiked = t[wide:] if placement == "narrow" else t[:wide]
                rows.append(dict(seed=seed, placement=placement, scales=scales, height=height,
                                 mse_asym=asym.breakdown.mse_total, mse_sinq=sinq.result.breakdown.mse_total,
                                 predicted=step_ratio((sinq.row_scales, t), asym_scales) - 1,
                                 spiked_t_over_rms=float(spiked.mean() / np.sqrt(np.mean(t**2)))))
    return rows


def spike_controls(config: Config) -> list[dict]:
    """Thay đổi MSE của SINQ128 so với Group128Asym, tỉ số của hai MSE trung bình qua các seed, kèm CI bootstrap ghép cặp."""
    study, analysis = config["a3"]["sinq_reversal"], config["analysis"]
    jobs = [(seed, study, config["a3"]["reversal_controls"], config["a3"]["decision_bits"], config["quantization"]["group_size"],
             settings_of(config)) for seed in range(study["first_seed"], study["first_seed"] + study["seeds"])]
    runs = [row for rows in parallel(_control_job, jobs, config["a3"]["tile_grid"]["workers"]) for row in rows]
    out = []
    for key in dict.fromkeys((r["placement"], r["scales"], r["height"]) for r in runs):
        rows = [r for r in runs if (r["placement"], r["scales"], r["height"]) == key]
        asym, sinq = (np.array([r[k] for r in rows]) for k in ("mse_asym", "mse_sinq"))
        # 12 chữ số: bỏ t thì hai phương án trùng nhau, phần lệch 1e-17 chỉ là thứ tự phép nhân và đổi theo máy
        change, low, high = (round(v, 12) + 0.0 for v in interval(sinq - asym, asym, analysis, np.random.default_rng(analysis["bootstrap_seed"])))
        out.append(dict(placement=key[0], scales=key[1], height=key[2], seeds=len(rows), relative_change=change, ci_low=low, ci_high=high,
                        predicted_change=float(np.median([r["predicted"] for r in rows])),
                        spiked_t_over_rms=float(np.median([r["spiked_t_over_rms"] for r in rows])),
                        winner="sinq128" if high < 0 else "group128_asym" if low > 0 else "uncertain"))
    return out


def input_weighted_ratio(row_scales: np.ndarray, col_scales: np.ndarray, asym_scales: np.ndarray, energy: np.ndarray) -> float:
    """ρ_v: ``step_ratio`` với mỗi cột được cân theo năng lượng đầu vào ``v_j``; mọi ``v_j`` bằng nhau thì trở lại ρ."""
    return float((row_scales**2).mean() * (energy @ col_scales**2) / energy.sum() / (asym_scales**2).mean())


def input_power_runs(config: Config, tiles) -> list[dict]:
    """Tỉ số sai số đầu ra SINQ128/Group128Asym của từng mảnh thật khi ``v_j = t_j^γ`` và các cột đầu vào không tương quan."""
    bits, group = config["a3"]["decision_bits"], config["quantization"]["group_size"]
    rows = []
    for meta, values in tiles:
        matrix = values.reshape(meta["rows"], -1)
        asym, asym_scales, _ = quantize_groupwise_asym(matrix, bits, group)
        sinq = quantize_sinq(matrix, bits, group, settings=settings_of(config))
        lost_asym, lost_sinq = (((matrix - r.restored.reshape(matrix.shape)) ** 2).sum(axis=0) for r in (asym, sinq.result))
        for power in config["a3"]["reversal_controls"]["input_powers"]:
            energy = sinq.col_scales ** float(power)
            rows.append(dict(tensor=meta["tensor"], bits=bits, input_power=power, output_ratio=float(energy @ lost_sinq / (energy @ lost_asym)),
                             predicted_ratio=input_weighted_ratio(sinq.row_scales, sinq.col_scales, asym_scales, energy)))
    return rows


def input_power_summary(rows: list[dict]) -> list[dict]:
    """Theo γ: số mảnh SINQ128 có sai số đầu ra cao hơn và số mảnh mà ``ρ_v − 1`` đúng dấu."""
    out = []
    for power in dict.fromkeys(r["input_power"] for r in rows):
        part = [r for r in rows if r["input_power"] == power]
        out.append(dict(input_power=power, tiles=len(part), sinq_higher=sum(r["output_ratio"] > 1 for r in part),
                        sign_correct=sum((r["output_ratio"] < 1) == (r["predicted_ratio"] < 1) for r in part),
                        median_output_ratio=float(np.median([r["output_ratio"] for r in part])),
                        median_predicted_ratio=float(np.median([r["predicted_ratio"] for r in part]))))
    return out


def crossing(groups_hit: np.ndarray, saved: np.ndarray, level: float) -> float:
    """Tỉ lệ nhóm mà mức giảm MSE rơi xuống ``level``, nội suy tuyến tính; ``nan`` nếu lưới không cắt mức đó."""
    below = np.flatnonzero(saved < level)
    if below.size == 0 or below[0] == 0:
        return float("nan")
    j = below[0]
    return float(groups_hit[j - 1] + (saved[j - 1] - level) / (saved[j - 1] - saved[j]) * (groups_hit[j] - groups_hit[j - 1]))


def break_even(config: Config) -> list[dict]:
    """Điểm hòa vốn của Group128 với MinMax ở INT4 theo độ cao ngoại lai, CI bốc lại seed theo cặp."""
    a3, analysis, controls = config["a3"], config["analysis"], config["a3"]["reversal_controls"]
    bits, group, n = a3["decision_bits"], config["quantization"]["group_size"], a3["regime_size"]
    level, counts = 1 - 4 ** (-32 / group), controls["outlier_counts"]
    rows = []
    for severity in controls["severities"]:
        grouped, single, hit = (np.empty((a3["regime_repeats"], len(counts))) for _ in range(3))
        for i in range(a3["regime_repeats"]):
            clean, order, signs = SyntheticGenerator.laplace_sample(a3["regime_seed"] + i, n)
            for j, count in enumerate(counts):
                data = clean.copy()
                data[order[:count]] = severity * clean.std() * signs[:count]
                grouped[i, j] = quantize_groupwise_numpy(data, bits, group)[0].breakdown.mse_total
                single[i, j] = quantize_tensor(data, bits, float(np.abs(data).max())).breakdown.mse_total
                hit[i, j] = np.unique(order[:count] // group).size * group / n
        point_at = lambda pick: crossing(hit[pick].mean(axis=0), 1 - grouped[pick].mean(axis=0) / single[pick].mean(axis=0), level)
        rng = np.random.default_rng(analysis["bootstrap_seed"])
        draws = [point_at(pick) for pick in rng.integers(len(hit), size=(analysis["bootstrap_samples"], len(hit)))]
        alpha = (1 - analysis["confidence"]) / 2
        low, high = np.quantile(draws, [alpha, 1 - alpha])
        rows.append(dict(severity=severity, bits=bits, group_size=group, seeds=len(hit), break_even_share=level,
                         groups_at_break_even=point_at(np.arange(len(hit))), ci_low=float(low), ci_high=float(high)))
    return rows


def outlier_groups(config: Config, tiles) -> list[dict]:
    """Tỉ lệ nhóm của mỗi mảnh thật có ít nhất một trọng số vượt 8σ của mảnh, cạnh tỉ số MSE MinMax/Group128 đo ở INT4."""
    bits, group = config["a3"]["decision_bits"], config["quantization"]["group_size"]
    rows = []
    for meta, values in tiles:
        magnitude = np.abs(values)
        single = quantize_tensor(values, bits, float(magnitude.max())).breakdown.mse_total
        rows.append(dict(tensor=meta["tensor"], groups=values.size // group,
                         groups_hit=float((magnitude.reshape(-1, group).max(axis=1) > 8 * values.std()).mean()),
                         minmax_over_group=single / quantize_groupwise_numpy(values, bits, group)[0].breakdown.mse_total))
    return rows


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi năm bảng đối chứng vào ``results/a3``."""
    tiles = load_blocks(config, "tiles")
    powers = input_power_runs(config, tiles)
    save_tables(config.path("results") / "a3", {
        "reversal_controls": spike_controls(config), "input_power_runs": powers, "input_power": input_power_summary(powers),
        "outlier_break_even": break_even(config), "tiles_outlier_groups": outlier_groups(config, tiles)})
    return {}
