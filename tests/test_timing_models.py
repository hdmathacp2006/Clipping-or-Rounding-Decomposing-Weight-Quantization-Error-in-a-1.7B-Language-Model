"""The memory-cost explanation of the timing slopes must be checked on sizes it was not fitted on."""
from pathlib import Path

import numpy as np

from src.core.config import Config
from src.core.io import read_csv_rows
from src.experiments.complexity import select_percentile
from src.experiments.timing_models import copy_model, median_ns, selection_summary
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy

ROOT = Path(__file__).resolve().parents[1]
SIZES = [2 ** k for k in range(19, 25)]


def test_copy_model_recovers_known_costs_and_predicts_held_out_sizes():
    """ns = 20 + 3 c(N) exactly: the fit on four sizes predicts the other two, a constant does not."""
    copy = {n: 1.0 + 0.5 * i for i, n in enumerate(SIZES)}
    fit = copy_model({n: 20 + 3 * c for n, c in copy.items()}, copy, 4)
    assert np.allclose([fit["fixed_ns"], fit["copies"]], [20, 3]) and fit["model_error"] < 1e-9
    assert np.isclose(fit["constant_error"], 1 - (20 + 3 * 1.75) / (20 + 3 * 3.5)) and fit["held_out"] == 2


def test_constant_cost_gives_slope_one_and_no_error():
    fit = copy_model({n: 30.0 for n in SIZES}, {n: 1.0 + i for i, n in enumerate(SIZES)}, 4)
    assert np.isclose(fit["slope"], 1) and fit["constant_error"] < 1e-12 and fit["model_error"] < 1e-9


def test_median_ns_takes_the_median_inside_each_run_first():
    rows = [dict(run=run, size=1000, seconds=s * 1e-6) for run, times in (("1", (1, 1, 9)), ("2", (3, 3, 3)), ("3", (2, 8, 2))) for s in times]
    assert np.isclose(median_ns(rows)[1000], 2) and np.isclose(median_ns(rows, per=4)[1000], 0.5)


def test_selection_summary_drops_sizes_inside_the_cache():
    """Below the L3 crossing the time is flat; the slope must come from the larger sizes only."""
    cache = [dict(method=m, phase="select", level="L3", crossing_n=n) for m, n in (("group128_asym", 2 ** 20 + 1), ("sinq128", 2 ** 19 + 1))]
    rows = [dict(run=1, method=m, phase="select", size=n, repeat=0, seconds=factor * 1e-9 * max(n, 2 ** 20) ** 1.2)
            for m, factor in (("group128_asym", 1), ("sinq128", 7)) for n in SIZES]
    asym, sinq = selection_summary(rows, cache)
    assert (asym["points"], sinq["points"]) == (4, 5) and np.allclose([asym["slope"], sinq["slope"], sinq["time_over_asym"]], [1.2, 1.2, 7])


def test_timed_percentile_is_the_one_the_quantizers_use():
    x = np.random.default_rng(3).normal(size=128 * 9 + 5)[:128 * 9]
    _, scales = quantize_groupwise_numpy(x, 4, 128, percentile=0.99)
    assert np.allclose(select_percentile("group128_quant", x, 128, 0.99) / 7, scales)
    _, scales, _ = quantize_groupwise_asym(x, 4, 128, percentile=0.99)
    low, high = select_percentile("group128_asym", x, 128, 0.99)
    assert np.allclose((high - low) / 15, scales)
    assert np.isclose(select_percentile("minmax", x, 0, 0.99), np.quantile(np.abs(x), 0.99))


def test_saved_copy_models_use_one_machine_each_and_hold_out_sizes():
    rows, analysis = read_csv_rows(ROOT / "results/tv3/copy_model.csv"), Config.load(ROOT / "config.yaml")["analysis"]
    assert {(r["machine"], r["method"]) for r in rows} == {(m, k) for m in ("laptop", "server")
                                                          for k in ("minmax", "group128_quant", "group128_asym", "sinq128")}
    assert all(int(r["fitted"]) == analysis["copy_model_fit_sizes"] and int(r["held_out"]) >= 2 for r in rows)
