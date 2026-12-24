"""Threshold sweep on tail-preserving contiguous row blocks of 21 Qwen projections (3 layers x 7).

Blocks come from ``scripts/extract_blocks.py``: whole consecutive rows around the row holding
max|w|, so each block keeps its tensor's largest weight and every group of 128 is 128 real
neighbouring weights. Group results are exact for these groups; per-tensor thresholds come
from the block's own percentiles (the block over-represents the tail slightly).
"""
from __future__ import annotations

import numpy as np

from src.config import Config
from src.io import read_json, sha256_file
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor


def load_blocks(config: Config, name: str = "blocks") -> list[tuple[dict, np.ndarray]]:
    """Return ``(metadata, float64 block)`` pairs of block set ``name`` after SHA-256 verification."""
    folder = config.path(name)
    parent = read_json(folder / "parent.json")
    path = folder / "blocks_bf16.npy"
    if parent["revision"] != config["model"]["revision"] or parent["blocks_npy_sha256"] != sha256_file(path):
        raise ValueError("Block fixture provenance mismatch")
    bits = np.load(path, allow_pickle=False)
    values = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return [(meta, values[meta["offset"]: meta["offset"] + meta["size"]]) for meta in parent["tensors"]]


def block_curves(config: Config, blocks):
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
    best = {}
    for row in curves:
        key = (row["tensor"], row["bits"], row["granularity"])
        if key not in best or row["mse_total"] < best[key]["mse_total"]:
            best[key] = row
    for row in best.values():
        yield dict(row, round_share=row["mse_round"] / row["mse_total"])


def minima_summary(config: Config, minima):
    """Spread of the per-tensor optimum p* and a tensor-bootstrap CI of its median."""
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


def leave_one_layer(config: Config, minima):
    """Median p* and rounding share with each layer dropped (``dropped_layer`` -1 keeps all tensors).

    ``share_at_median`` and the neighbouring grid points show why a median bootstrap CI collapses:
    on a discrete grid where most tensors share p*, every resample has the same median.
    """
    q = config["quantization"]
    grid = np.array(sorted(set(q["percentiles"] + config["a3"]["refinement_percentiles"])))
    keys = sorted({(r["bits"], r["granularity"]) for r in minima})
    layers = sorted({int(r["layer"]) for r in minima})
    for bits, granularity in keys:
        rows = [r for r in minima if (r["bits"], r["granularity"]) == (bits, granularity)]
        for dropped in [-1, *layers]:
            kept = [r for r in rows if int(r["layer"]) != dropped]
            p = np.array([r["percentile"] for r in kept])
            median = float(np.median(p))
            yield dict(bits=bits, granularity=granularity, dropped_layer=dropped, tensors=p.size, median_p=median,
                       median_round_share=float(np.median([r["round_share"] for r in kept])),
                       share_at_median=float(np.mean(p == median)),
                       grid_below=float(grid[grid < median][-1]) if median > grid[0] else None,
                       grid_above=float(grid[grid > median][0]) if median < grid[-1] else None)


def fine_minima(config: Config, blocks) -> tuple[list[dict], list[dict]]:
    """Optimum p* of each block on a dense grid, and a bootstrap CI of its median over blocks.

    The main sweep has 14 grid points, so most Group128 INT4 blocks share P99.5 and the CI of the median
    collapses to one point. Here the step is ``fine_grid.step`` and p* varies between blocks. Blocks of one
    layer are not independent, so the CI is computed twice: resampling blocks, and resampling layers.
    """
    settings, analysis = config["a3"]["fine_grid"], config["analysis"]
    group = config["quantization"]["group_size"]
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    alpha = (1 - analysis["confidence"]) / 2
    rows, summary = [], []
    for bits, (low, high, step) in settings.items():
        grid = [round(low + i * step, 10) for i in range(int(round((high - low) / step)) + 1)]
        for meta, values in blocks:
            magnitude = np.abs(values)
            curves = {
                "tensor": [quantize_tensor(values, bits, float(t)) for t in np.quantile(magnitude, grid)],
                "group": [quantize_groupwise_numpy(values, bits, group, percentile=p)[0] for p in grid],
                "group_asym": [quantize_groupwise_asym(values, bits, group, percentile=p)[0] for p in grid]}
            for granularity, results in curves.items():
                totals = np.array([r.breakdown.mse_total for r in results])
                i = int(totals.argmin())
                b = results[i].breakdown
                rows.append(dict(tensor=meta["tensor"], layer=meta["layer"], projection=meta["projection"], bits=bits,
                                 granularity=granularity, percentile=grid[i], mse_total=b.mse_total,
                                 round_share=b.mse_round / b.mse_total, gain_over_p100=1 - totals[i] / totals[-1],
                                 # the flat part of the curve: thresholds within 1% of the minimum
                                 within_1pct_low=grid[int(np.flatnonzero(totals <= 1.01 * totals[i])[0])],
                                 within_1pct_high=grid[int(np.flatnonzero(totals <= 1.01 * totals[i])[-1])]))
        for granularity in ("tensor", "group", "group_asym"):
            subset = [r for r in rows if (r["bits"], r["granularity"]) == (bits, granularity)]
            p = np.array([r["percentile"] for r in subset])
            layers = sorted({r["layer"] for r in subset})
            by_layer = [np.array([r["percentile"] for r in subset if r["layer"] == layer]) for layer in layers]
            draws = analysis["bootstrap_samples"]
            blocks_ci = np.quantile(np.median(rng.choice(p, size=(draws, p.size)), axis=1), [alpha, 1 - alpha])
            picks = rng.integers(len(layers), size=(draws, len(layers)))
            layers_ci = np.quantile([np.median(np.concatenate([by_layer[i] for i in pick])) for pick in picks],
                                    [alpha, 1 - alpha])
            summary.append(dict(bits=bits, granularity=granularity, tensors=p.size, step=step, median_p=float(np.median(p)),
                                ci_low=float(blocks_ci[0]), ci_high=float(blocks_ci[1]),
                                layer_ci_low=float(layers_ci[0]), layer_ci_high=float(layers_ci[1]),
                                min_p=float(p.min()), max_p=float(p.max()), distinct=int(np.unique(p).size),
                                median_round_share=float(np.median([r["round_share"] for r in subset])),
                                median_gain_over_p100=float(np.median([r["gain_over_p100"] for r in subset])),
                                median_flat_low=float(np.median([r["within_1pct_low"] for r in subset])),
                                median_flat_high=float(np.median([r["within_1pct_high"] for r in subset]))))
    return rows, summary


def block_traits(config: Config, blocks):
    """Amplitude, kurtosis and outlier density pG of each real block: the decision-table axes."""
    from src.sweep import tensor_traits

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


def run_blocks(config: Config) -> dict[str, list[dict]]:
    """Write ``results/a3/blocks_*.csv``, the identity and FP32 bounds and the block figures."""
    from src import block_studies as studies
    from src.io import read_csv_rows
    from src.reporting import save_table

    folder = config.path("results") / "a3"
    blocks = load_blocks(config)
    sigma = studies.sigmas(blocks)
    curves = list(block_curves(config, blocks))
    minima = list(block_minima(curves))
    traits = list(block_traits(config, blocks))
    bands = list(studies.curve_bands(curves, sigma))
    grids = list(studies.group_size_grids(config, blocks, sigma))
    grid_summary = list(studies.group_grid_summary(grids))
    signal = list(studies.signal_correlation(config, blocks))
    fixture_curves = read_csv_rows(folder / "percentile_sweep.csv")
    tables = {"blocks_sweep": curves, "blocks_minima": minima,
              "blocks_summary": list(minima_summary(config, minima)),
              "blocks_leave_one_layer": list(leave_one_layer(config, minima)), "blocks_traits": traits,
              "blocks_curve_bands": bands, "blocks_decision": list(studies.decision_on_blocks(config, blocks, traits)),
              "blocks_group_grids": grids, "blocks_group_grid_summary": grid_summary,
              "signal_correlation": signal, "signal_correlation_summary": list(studies.signal_summary(signal)),
              "identity_bound": list(studies.identity_bounds({"fixture": fixture_curves, "blocks": curves})),
              "fp32_dequant_bound": list(studies.fp32_dequant_bounds(config, blocks))}
    tables["blocks_fine_minima"], tables["blocks_fine_summary"] = fine_minima(config, blocks)
    tables["switch_sweep"] = studies.switch_sweep(config, blocks)
    tables["switch_summary"] = studies.switch_summary(config, tables["switch_sweep"])
    for name, rows in tables.items():
        save_table(folder / f"{name}.csv", rows)
    studies.plot_bands(folder / "blocks_threshold_curves.png", bands, minima)
    studies.plot_group_grids(folder / "blocks_group_size_tradeoff.png", grid_summary)
    tables["blocks_curves"] = curves
    return tables
