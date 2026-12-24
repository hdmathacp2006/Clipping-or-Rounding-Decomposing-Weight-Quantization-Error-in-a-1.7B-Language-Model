"""CPU studies on full-height ``N x 128`` tiles of 21 Qwen projections, and the counter-experiment of SINQ128.

SINQ balances whole columns, so its error cannot be measured on the 32-row blocks. The tiles of
``scripts/extract_blocks.py --set tiles`` keep every row, and all four methods are compared on them: the
threshold curves (main result), the balancing trace, the winners, and predictions S1, S5 and S6 of
``report/du_doan_sinq.md``. S2-S4 need the model.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Iterable

import numpy as np

from src.blocks import load_blocks
from src.config import Config
from src.io import save_table
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.scoring import spearman, verdict, winners
from src.tv3_sinq import SinqSettings, balance, balanced, quantize_sinq, to_tiles
from src.uncertainty import interval

GRANULARITY = {"tensor": "minmax", "group": "group128_quant", "group_asym": "group128_asym", "sinq": "sinq128"}


def settings_of(config: Config) -> SinqSettings:
    return SinqSettings(**config["quantization"]["sinq"])


def _parallel(function: Callable, jobs: Iterable[Any], workers: int) -> list[Any]:
    """Map in job order, so the output does not depend on the number of processes."""
    with ProcessPoolExecutor(max_workers=min(workers, os.cpu_count() or 1)) as pool:
        return list(pool.map(function, jobs))


def grids(config: Config) -> dict[int, list[float]]:
    """Percentiles per bit width: a few coarse points for the shape, then the dense grid around the minimum."""
    study = config["a3"]["tile_grid"]
    out = {}
    for bits, (low, high, step) in study["dense"].items():
        dense = [round(low + i * step, 10) for i in range(int(round((high - low) / step)) + 1)]
        out[bits] = sorted({p for p in study["coarse"] if p < low} | set(dense))
    return out


def _sweep_tile(job) -> list[dict]:
    meta, values, grid, group, settings = job
    matrix = values.reshape(meta["rows"], -1)
    magnitude = np.abs(values)
    found = balance(to_tiles(matrix, group), settings)
    rows = []
    for bits, percentiles in grid.items():
        thresholds = np.quantile(magnitude, percentiles)
        # the thresholds quantize_groupwise_numpy would compute itself, one sort for the whole grid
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
    """Clipping, rounding and total MSE of the four methods at every percentile of every tile."""
    group, settings = config["quantization"]["group_size"], settings_of(config)
    jobs = [(meta, values, grids(config), group, settings) for meta, values in tiles]
    return [row for rows in _parallel(_sweep_tile, jobs, config["a3"]["tile_grid"]["workers"]) for row in rows]


def tile_minima(curves: list[dict]) -> list[dict]:
    """Lowest total MSE of each tile, the rounding share there, the gain over P100 and the flat part of the curve."""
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
    """Median optimum of the 21 tiles with two CIs: resampling tiles, and resampling the three layers.

    Tiles of one layer are not independent; with three layers the second interval is coarse but honest about it.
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


def _row_kurtosis(matrix: np.ndarray) -> float:
    centred = matrix - matrix.mean(axis=1, keepdims=True)
    return float(np.mean((centred**4).mean(axis=1) / (centred**2).mean(axis=1) ** 2 - 3))


def extreme_share(matrix: np.ndarray, columns: int) -> float:
    """Share of the row maxima and minima held by the ``columns`` columns with the largest standard deviation.

    SINQ sizes the column scales by standard deviation, but the step of a group is set by its two extremes. The scales
    can only shrink the steps if the columns they divide are the ones holding those extremes.
    """
    wide = np.argsort(matrix.std(axis=0, ddof=1))[-columns:]
    return float(np.isin(np.concatenate([matrix.argmax(axis=1), matrix.argmin(axis=1)]), wide).mean())


def step_ratio(found_scales: tuple[np.ndarray, np.ndarray], asym_scales: np.ndarray) -> float:
    """MSE_SINQ / MSE_Asym expected from step sizes alone, with rounding error variance step^2 / 12 in both."""
    row, col = found_scales
    return float((row**2).mean() * (col**2).mean() / (asym_scales**2).mean())


def _trace_tile(job) -> list[dict]:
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
    """Imbalance before and after, the kept round, and the unclipped weight MSE of the four methods on every tile."""
    quant, tolerance = config["quantization"], float(config["holdout"]["tie_tolerance"])
    jobs = [(name, meta, values, quant["bits"], quant["group_size"], settings_of(config), tolerance,
             config["a3"]["sinq_traits"]["top_columns"])
            for name, tiles in sets.items() for meta, values in tiles]
    return [row for rows in _parallel(_trace_tile, jobs, config["a3"]["tile_grid"]["workers"]) for row in rows]


def trait_study(config: Config, trace: list[dict]) -> tuple[list[dict], list[dict]]:
    """Which trait of a tile tells whether balancing lowers its INT4 weight MSE?

    Exploratory: ``extreme_share`` was picked after the MSE of both sets had been seen. ``sinq_rule`` fits its cut on
    ``tiles`` and counts the hits on ``tiles_holdout``; the trait itself still needs a set nobody has looked at.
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


def spiked_tile(seed: int, shape, wide_columns: int, wide_scale: float, amplitude: float) -> np.ndarray:
    """Tile where large standard deviation and large extremes sit in different columns.

    ``wide_columns`` columns are uniform with standard deviation ``wide_scale`` (short tails); the others are N(0, 1) and
    hold one weight of ``amplitude`` sigma per row. Balancing divides the wide columns, so the spikes set the steps.
    """
    rng = np.random.default_rng(seed)
    tile = rng.normal(size=shape)
    tile[:, :wide_columns] = wide_scale * np.sqrt(3) * rng.uniform(-1, 1, (shape[0], wide_columns))
    places, signs = rng.integers(wide_columns, shape[1], shape[0]), rng.choice([-1.0, 1.0], shape[0])
    if amplitude:
        tile[np.arange(shape[0]), places] = signs * amplitude
    return tile


def synthetic_tile(seed: int, shape, column_ratio: float, amplitude: float, outliers: int) -> np.ndarray:
    """Gaussian tile whose column scales span ``column_ratio`` and that holds ``outliers`` weights of ``amplitude`` sigma.

    Positions, signs and column order depend on the seed only, so every setting of one seed is paired.
    """
    rng = np.random.default_rng(seed)
    tile = rng.normal(size=shape) * np.geomspace(1 / column_ratio, 1, shape[1])[rng.permutation(shape[1])]
    places, signs = rng.choice(tile.size, outliers, replace=False), rng.choice([-1.0, 1.0], outliers)
    if amplitude:
        tile.ravel()[places] = signs * amplitude
    return tile


def _synthetic_job(job) -> list[dict]:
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
    """When does balancing stop paying? Paired by seed, one trait changed at a time.

    ``column_ratio`` and ``outlier`` were announced in ``report/du_doan_sinq.md`` (S6). ``spike`` was added afterwards,
    once the real tiles had pointed at ``extreme_share``: it is an explanation, not a confirmed prediction.
    """
    study, analysis = config["a3"]["sinq_reversal"], config["analysis"]
    jobs = [(seed, study, config["a3"]["decision_bits"], config["quantization"]["group_size"], settings_of(config))
            for seed in range(study["first_seed"], study["first_seed"] + study["seeds"])]
    runs = [row for rows in _parallel(_synthetic_job, jobs, config["a3"]["tile_grid"]["workers"]) for row in rows]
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


def sinq_verdicts(config: Config, trace: list[dict], summary: list[dict], reversal: list[dict]) -> list[dict]:
    """S1, S5 and S6 of ``report/du_doan_sinq.md`` against the bounds written there; S2-S4 wait for the GPU run."""
    c = config["a3"]["sinq_criteria"]
    held = [r for r in trace if (r["tile_set"], r["bits"]) == ("tiles_holdout", 4)]
    lower = sum(r["mse_sinq128"] < r["mse_group128_asym"] for r in held)
    best = next(r for r in summary if (r["bits"], r["granularity"]) == (4, "sinq"))
    equal, spread = (next(r for r in reversal if (r["axis"], r["column_ratio"]) == ("column_ratio", ratio))
                     for ratio in c["s6_ratios"])
    ci = lambda r: f'Δ MSE {r["delta_mse"]:.3g} [{r["ci_low"]:.3g}; {r["ci_high"]:.3g}]'
    return [
        dict(experiment="S1", owner="ThanhVien3",
             prediction="INT4, tập giữ lại: SINQ128 không luôn giảm MSE trọng số so với Group128Asym",
             measured=f"SINQ128 thấp hơn ở {lower}/{len(held)} mảnh", verdict=verdict(lower < c["s1_tiles"])),
        dict(experiment="S5", owner="ThanhVien3",
             prediction="INT4: trung vị phân vị tối ưu của SINQ128 trong [P99; P99,9], làm tròn trên 50 % MSE",
             measured=f'trung vị P{100 * best["median_p"]:.2f}, làm tròn {100 * best["median_round_share"]:.1f} %',
             verdict=verdict(c["s5_percentiles"][0] <= best["median_p"] <= c["s5_percentiles"][1]
                             and best["median_round_share"] > c["s5_round_share"])),
        dict(experiment="S6", owner="ThanhVien3",
             prediction=f'κ = {c["s6_ratios"][0]}: SINQ128 không thấp hơn; κ = {c["s6_ratios"][1]}: thấp hơn',
             measured=f'κ = {c["s6_ratios"][0]}: {ci(equal)}; κ = {c["s6_ratios"][1]}: {ci(spread)}',
             verdict=verdict(equal["ci_high"] >= 0 and spread["ci_high"] < 0)),
        *(dict(experiment=e, owner="ThanhVien3", prediction=p, measured="chưa có lượt GPU trong data/saved_runs",
               verdict="untested")
          for e, p in (("S2", "INT4: sai số đầu ra của SINQ128 thấp hơn ở ≥ 118/196 ma trận"),
                       ("S3", "INT4: PPL của SINQ128 thấp hơn Group128Asym, CI ghép cặp dưới 0"),
                       ("S4", "INT8: chênh NLL/token trong ±0,005")))]


def run_tiles(config: Config) -> dict[str, list[dict]]:
    """Write ``results/a3/tiles_*.csv``, ``sinq_*.csv`` and the main figure."""
    from src.block_studies import curve_bands, plot_bands, sigmas

    folder = config.path("results") / "a3"
    sets = {name: load_blocks(config, name) for name in ("tiles", "tiles_holdout")}
    curves = threshold_curves(config, sets["tiles"])
    minima = tile_minima(curves)
    trace = balance_study(config, sets)
    runs, reversal = counter_experiment(config)
    traits, rule = trait_study(config, trace)
    summary = minima_summary(config, minima)
    tables = {"tiles_sweep": curves, "tiles_minima": minima, "tiles_summary": summary,
              "tiles_curve_bands": list(curve_bands(curves, sigmas(sets["tiles"]))), "tiles_methods": trace,
              "sinq_traits": traits, "sinq_rule": rule, "sinq_reversal_runs": runs, "sinq_reversal": reversal,
              "sinq_verdicts": sinq_verdicts(config, trace, summary, reversal)}
    for name, rows in tables.items():
        save_table(folder / f"{name}.csv", rows)
    plot_bands(folder / "tiles_threshold_curves.png", tables["tiles_curve_bands"], minima)
    return tables
