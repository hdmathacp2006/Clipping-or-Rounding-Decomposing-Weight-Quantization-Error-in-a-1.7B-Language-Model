"""SINQ128: hand-computed balancing, reconstruction, error split and its limits."""
from pathlib import Path

import numpy as np
import pytest

from src.experiments.block_data import load_blocks
from src.core.config import Config
from src.quant.quantize import quantize_groupwise_asym
from src.experiments.sinq_balance import extreme_share, step_ratio
from src.experiments.sinq_reversal import spiked_tile
from src.quant.strategies import build_all_strategies, build_rowwise_strategies
from src.quant.tv3_sinq import SinqSettings, balance, balanced, imbalance, quantize_sinq, to_tiles

ROOT = Path(__file__).resolve().parents[1]
HAND = np.array([[8.0, 1.0], [-8.0, -1.0]])


def weights(seed=5, rows=64, columns=256, kappa=20.0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, columns)) * 0.02 * np.geomspace(1, kappa, columns)[rng.permutation(columns)]


def test_hand_example_keeps_the_best_round_not_the_last():
    """I = 8 at the start and 4 after round 1 with t = (2, 1), r = (2, 2); round 2 is worse, so round 1 is kept.

    Round 2 by hand: the column ratios are 2 and 0.5 (raised to 0.7, then log t_2 stops at -0.3), the row ratio is
    0.75, so t = (4, e^-0.3), r = (1.5, 1.5), the rows become (a, b) = (4/3, 1/(1.5 e^-0.3)) and I = 2a/(a - b) = 6.15.
    """
    found = balance(HAND[None], SinqSettings(rounds=3, target_eps=0.0))  # eps = 0 keeps the hand numbers exact
    a, b = 4 / 3, 1 / (1.5 * np.exp(-0.3))
    np.testing.assert_allclose([h[0] for h in found.history], [8, 4, 2 * a / (a - b)], rtol=1e-12)
    assert found.chosen[0] == 1 and found.initial[0] == pytest.approx(8) and found.best[0] == pytest.approx(4)
    np.testing.assert_allclose(found.col.ravel(), [2, 1])
    np.testing.assert_allclose(found.row.ravel(), [2, 2])


def test_imbalance_uses_the_sample_standard_deviation():
    """Four rows (±1, ∓1): row std √2 (n - 1 = 1), column std √(4/3) (n - 1 = 3), so I = √1.5; dividing by n would give 1."""
    tile = np.array([[1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, 1.0]])
    assert imbalance(tile[None]).item() == pytest.approx(np.sqrt(1.5), rel=1e-15)


def test_imbalance_properties():
    tiles = to_tiles(weights(), 128)
    before = imbalance(tiles)
    assert (before >= 1).all()
    np.testing.assert_allclose(imbalance(-3 * tiles), before, rtol=1e-12)
    np.testing.assert_array_equal(imbalance(np.array([[[1.0, -1.0], [-1.0, 1.0]]])), 1)
    found = balance(tiles)
    assert (found.best <= found.initial).all()
    row_column_scaled = tiles / found.row / found.col
    np.testing.assert_allclose(imbalance(row_column_scaled).ravel(), found.best, rtol=1e-10)


def test_scales_undo_exactly_and_each_tile_is_independent():
    w = weights()
    found = balance(to_tiles(w, 128))
    scaled, spread = balanced(w, found, 128)
    np.testing.assert_allclose(scaled * spread, w, rtol=1e-14)
    alone = balance(to_tiles(w[:, 128:], 128))
    np.testing.assert_allclose(alone.row[0], found.row[1], rtol=1e-13)
    np.testing.assert_allclose(alone.col[0], found.col[1], rtol=1e-13)


@pytest.mark.parametrize("bits", (4, 8))
@pytest.mark.parametrize("percentile", (1.0, 0.99))
def test_stored_parts_restore_the_weights_and_errors_add_up(bits, percentile):
    w = weights()
    out = quantize_sinq(w, bits, percentile=percentile)
    codes = out.result.codes.reshape(-1, 128).astype(float)
    rebuilt = (out.row_scales[:, None] * (codes - out.zero_points[:, None])).reshape(w.shape) * out.col_scales
    np.testing.assert_allclose(rebuilt, out.result.restored, rtol=1e-12, atol=1e-18)
    parts = out.result.breakdown
    assert parts.mse_total == pytest.approx(np.mean((w - out.result.restored) ** 2), rel=1e-12)
    assert parts.mse_total == pytest.approx(parts.mse_clip + parts.mse_round, rel=1e-9)
    assert abs(parts.mse_cross) < 1e-12 * parts.mse_total
    if percentile < 1:
        assert parts.mse_clip > 0
    if percentile == 1:  # also at the range ends, which rounding the zero-point moves by at most half a step
        half_step = np.repeat(out.row_scales, 128).reshape(w.shape) * out.col_scales / 2
        assert (np.abs(w - out.result.restored) <= half_step * (1 + 1e-9)).all()


def test_without_balancing_it_is_group128_asym():
    """Injected sameness: with one round nothing is rescaled, so every number equals Group128Asym."""
    w = weights()
    out = quantize_sinq(w, 4, settings=SinqSettings(rounds=1)).result
    reference = quantize_groupwise_asym(w, 4, 128)[0]
    np.testing.assert_array_equal(out.codes, reference.codes)
    np.testing.assert_array_equal(out.restored, reference.restored)
    assert out.breakdown.mse_total == pytest.approx(reference.breakdown.mse_total, rel=1e-14)


def test_forgetting_the_column_scale_is_caught():
    """Injected error: dropping t when restoring must change the measured MSE by orders of magnitude."""
    w = weights()
    out = quantize_sinq(w, 4)
    codes = out.result.codes.reshape(-1, 128).astype(float)
    broken = (out.row_scales[:, None] * (codes - out.zero_points[:, None])).reshape(w.shape)
    assert np.mean((w - broken) ** 2) > 10 * out.result.breakdown.mse_total


def test_unequal_columns_gain_and_odd_width_is_refused():
    w = weights(kappa=100.0)
    assert quantize_sinq(w, 4).result.breakdown.mse_total < quantize_groupwise_asym(w, 4, 128)[0].breakdown.mse_total
    with pytest.raises(ValueError):
        quantize_sinq(w[:, :200], 4)


def test_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    w = weights()
    for bits in (4, 8):
        a, b = quantize_sinq(w, bits, percentile=0.995), quantize_sinq(torch.tensor(w), bits, percentile=0.995)
        np.testing.assert_allclose(b.col_scales.numpy(), a.col_scales, rtol=1e-12)
        np.testing.assert_allclose(b.row_scales.numpy(), a.row_scales, rtol=1e-12)
        np.testing.assert_allclose(b.result.restored.numpy(), a.result.restored, rtol=1e-10, atol=1e-15)


def test_extreme_share_counts_row_extremes_in_the_widest_columns():
    """Column 0 has the largest sigma. It holds the maximum of row 0 and the minimum of row 1: 2 of the 6 extremes."""
    matrix = np.array([[9.0, 1.0, 2.0], [-9.0, 1.0, 2.0], [0.0, 1.0, -1.0]])
    assert extreme_share(matrix, 1) == pytest.approx(2 / 6)


def test_step_ratio_is_one_without_balancing_and_predicts_the_measured_mse():
    rng = np.random.default_rng(12)
    scales = rng.uniform(1, 2, 50)
    assert step_ratio((scales, np.ones(128)), scales) == pytest.approx(1)
    tile = rng.normal(size=(512, 128)) * np.geomspace(0.05, 1, 128)
    sinq = quantize_sinq(tile, 4, 128)
    asym, steps, _ = quantize_groupwise_asym(tile, 4, 128)
    measured = sinq.result.breakdown.mse_total / asym.breakdown.mse_total
    assert measured < 0.8
    assert step_ratio((sinq.row_scales, sinq.col_scales), steps) == pytest.approx(measured, rel=0.05)


def test_spiked_tile_puts_the_row_extremes_outside_the_wide_columns():
    quiet, spiked = (spiked_tile(3, (256, 128), 64, 4.0, a) for a in (0.0, 8.0))
    assert np.argmax(np.abs(spiked), axis=1).min() >= 64 and np.argmax(np.abs(quiet), axis=1).max() < 64
    assert np.array_equal(quiet[:, :64], spiked[:, :64]) and (quiet != spiked).sum() == 256


def test_rowwise_registry_leaves_out_the_method_that_needs_whole_columns():
    assert set(build_all_strategies({})) - set(build_rowwise_strategies({})) == {"sinq128"}


@pytest.mark.parametrize("name", ("tiles", "tiles_holdout"))
def test_tiles_are_the_columns_named_before_the_measurement(name):
    config = Config.load(ROOT / "config.yaml")
    tiles = load_blocks(config, name)
    assert len(tiles) == 7 * len(config[name]["layers"]) and {m["layer"] for m, _ in tiles} == set(config[name]["layers"])
    assert all(m["rows"] == m["shape"][0] and values.size == 128 * m["rows"] for m, values in tiles)


def test_model_verdicts_follow_the_bounds_written_before_the_run():
    from src.predictions.sinq import model_verdicts

    config = Config.load(ROOT / "config.yaml")
    assert model_verdicts(config, [], []) == {}
    rows = [dict(bits=4, output_ratio=0.9)] * 117 + [dict(bits=4, output_ratio=1.1)] * 79
    ci = lambda bits, delta, low, high: dict(first=f"group128_asym_int{bits}", second=f"sinq128_int{bits}",
                                             delta_nll_per_token=delta, ci_low=low, ci_high=high)
    missed = model_verdicts(config, rows, [ci(4, -0.01, -0.03, 0.001), ci(8, 0.006, 0.0, 0.01)])
    assert {k: v["verdict"] for k, v in missed.items()} == {"S2": "wrong", "S3": "wrong", "S4": "wrong"}
    rows[-1] = dict(bits=4, output_ratio=0.99)
    held = model_verdicts(config, rows, [ci(4, -0.01, -0.03, -0.001), ci(8, -0.004, -0.02, 0.01)])
    assert {k: v["verdict"] for k, v in held.items()} == {"S2": "correct", "S3": "correct", "S4": "correct"}


def test_column_input_fit_sees_a_product_that_stays_constant():
    from src.gpu.threshold_mechanism import column_input_fit

    std = np.geomspace(1, 8, 64)
    fit = column_input_fit(std, 3 / std)
    assert fit["r2"] == pytest.approx(1) and fit["slope"] == pytest.approx(-1) and fit["spearman"] == pytest.approx(1)
