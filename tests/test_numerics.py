"""Numerical checks: strategy registry, hand-computed cases for every grid, Group128/Asym properties, interval width."""
from __future__ import annotations

import numpy as np
import pytest

from src.strategies import ThresholdRequest


def test_build_all_strategies_has_four_canonical_methods() -> None:
    """Verify the canonical four A3 strategies (one per team member)."""
    from pathlib import Path

    from src.config import Config
    from src.strategies import build_all_strategies

    cfg = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
    assert tuple(build_all_strategies(cfg["quantization"])) == (
        "minmax",
        "aciq_laplace",
        "group128_asym",
        "group128_quant",
    )





def test_per_tensor_hand_case_ties_and_code_limits() -> None:
    """INT4, c = 7, so s = 1: ties go to even, 8.4 is clipped to 7 and -9 to -7 (code -8 is never used)."""
    from src.quantize import quantize_tensor

    values = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 8.4, -9.0])
    result = quantize_tensor(values, bits=4, threshold=7.0)
    np.testing.assert_array_equal(result.restored, [0, 2, 2, 0, -2, 7, -7])
    assert result.breakdown.mse_clip == pytest.approx((1.4**2 + 2**2) / 7, rel=1e-12)
    assert result.breakdown.mse_round == pytest.approx(5 * 0.25 / 7, rel=1e-12)


def test_asym_hand_case_zero_point_and_ties() -> None:
    """INT4 group on [-5.6, 9.4]: s = 15/15 = 1, -lo/s = 5.6 so z = 6 and the grid covers [-6, 9].

    9.4 is clipped to 9; 0.5 + 6 = 6.5 -> 6 -> 0 and 1.5 + 6 = 7.5 -> 8 -> 2 (ties to even); -5.6 -> -6.
    """
    from src.quantize import quantize_groupwise_asym

    values = np.array([-5.6, 9.4, 0.5, 1.5])
    result = quantize_groupwise_asym(values, 4, 4)[0]
    np.testing.assert_allclose(result.restored, [-6, 9, 0, 2], atol=1e-12)
    assert result.breakdown.mse_clip == pytest.approx(0.4**2 / 4, rel=1e-9)


def test_asym_percentile_splits_the_clipped_mass_between_both_tails() -> None:
    """-50..50 at p = 0.9 keeps quantiles 0.05 and 0.95, i.e. [-45, 45]: s = 90/15 = 6, z = rint(7.5) = 8, grid [-48, 42]."""
    from src.quantize import quantize_groupwise_asym

    restored = quantize_groupwise_asym(np.linspace(-50.0, 50.0, 101), 4, 101, percentile=0.9)[0].restored
    np.testing.assert_allclose([restored.min(), restored.max()], [-48, 42], atol=1e-9)


def test_aciq_threshold_never_exceeds_the_largest_weight() -> None:
    """On +-1 weights beta = max = 1 while u* > 1, so the Laplace formula alone would leave unused codes."""
    from src.tv2_aciq import AciqLaplace

    assert AciqLaplace().select(ThresholdRequest(np.tile([1.0, -1.0], 64), 4)) == 1.0


def test_document_intervals_have_the_stated_confidence() -> None:
    """With equal token counts the 95% interval of the mean is close to +-1.96 SD/sqrt(n); 90% would be 16% shorter."""
    from src.uncertainty import BootstrapUQ

    n, tokens = 400, np.full(400, 10.0)
    diff = np.random.default_rng(5).normal(0.0, 1.0, n)
    expected = 2 * 1.96 * diff.std() / np.sqrt(n) / 10
    uq = BootstrapUQ(4000, 0.95, 3)
    _, low, high = uq.ratio_interval(diff, tokens, np.random.default_rng(3))
    assert high - low == pytest.approx(expected, rel=0.06)
    # exp is linear for small NLL, so the same width holds for the perplexity interval
    assert uq.delta_ppl(np.zeros(n), diff * 1e-6, tokens).width == pytest.approx(expected * 1e-6, rel=0.06)


def test_group128_hand_computed_two_groups() -> None:
    """TV4 hand case: G=4, INT4 (Q=7), scales 1/7 and 2/7, ties round half to even.

    Group 1 = [1/7, -1, 0.5, 0]: 0.5*7 = 3.5 -> 4, error 1/14.
    Group 2 = [2, 0.3, -1, 2/7]: 0.3*3.5 = 1.05 -> 1, error 1/70; -1*3.5 = -3.5 -> -4, error 1/7.
    SSE_round = 1/196 + 1/4900 + 1/49 = 126/4900, MSE = 126/39200; no clipping.
    """
    from src.quantize import quantize_groupwise_numpy

    values = np.array([1 / 7, -1, 0.5, 0, 2, 0.3, -1, 2 / 7])
    result, scales = quantize_groupwise_numpy(values, bits=4, group_size=4)
    np.testing.assert_allclose(scales, [1 / 7, 2 / 7], rtol=1e-15)
    np.testing.assert_array_equal(result.codes, [1, -7, 4, 0, 7, 1, -4, 1])
    assert result.breakdown.mse_clip == 0.0
    assert result.breakdown.mse_round == pytest.approx(126 / 39200, rel=1e-12)


def test_group128_asym_integer_zp_preserves_zero_and_beats_fixture_mse() -> None:
    """Verify Group128Asym uses integer zero-point (Q(0)==0), excludes tail padding, and cuts INT4 MSE >30%."""
    from pathlib import Path

    from src.config import Config
    from src.sweep import fixture
    from src.strategies import Group128Asym, Group128Quant

    rng = np.random.default_rng(99)
    x = rng.uniform(-0.3, 0.7, size=128 * 2 + 17)
    x[5] = 0.0
    x[-1] = 0.0
    asym = Group128Asym(group_size=128)
    res, _scales, zps = asym.quantize_with_scales_and_zps(ThresholdRequest(x, bits=4))
    assert zps.dtype == np.uint8
    assert np.all((zps >= 0) & (zps <= 15))
    assert res.restored[5] == 0.0
    assert res.restored[-1] == 0.0
    b = res.breakdown
    assert b.mse_total == pytest.approx(b.mse_clip + b.mse_round + b.mse_cross, rel=1e-12, abs=1e-15)

    root = Path(__file__).resolve().parents[1]
    w = fixture(Config.load(root / "config.yaml"))
    req = ThresholdRequest(w, bits=4)
    gm = Group128Quant(128).quantize(req)
    ga = asym.quantize(req)
    assert ga.breakdown.mse_total < 0.70 * gm.breakdown.mse_total


def test_modal_group_asym_entrypoint_available() -> None:
    """Verify scripts.run_modal exposes group_asym and strategy_gpu."""
    pytest.importorskip("modal")
    from scripts import run_modal

    assert callable(run_modal.group_asym)
    assert hasattr(run_modal.strategy_gpu, "remote")


def test_groupwise_edge_cases_and_synthetic_generator() -> None:
    """Verify empty inputs, invalid parameters, and SyntheticGenerator determinism."""
    from src.synthetic import SyntheticGenerator
    from src.quantize import quantize_groupwise, quantize_groupwise_asym

    empty = np.array([], dtype=np.float64)
    res_sym, scales_sym = quantize_groupwise(empty, bits=4, group_size=128)
    assert res_sym.breakdown.n == 0 and scales_sym.size == 0
    res_asym, scales_asym, zps_asym = quantize_groupwise_asym(empty, bits=4, group_size=128)
    assert res_asym.breakdown.n == 0 and scales_asym.size == 0 and zps_asym.size == 0

    with pytest.raises(ValueError, match="Group size"):
        quantize_groupwise(np.ones(4), bits=4, group_size=0)
    with pytest.raises(ValueError, match="Unsupported bit-width"):
        quantize_groupwise_asym(np.ones(4), bits=3, group_size=4)

    a = SyntheticGenerator.laplace_with_outliers(seed=23, size=256, fraction=0.05, severity=8.0)
    b = SyntheticGenerator.laplace_with_outliers(seed=23, size=256, fraction=0.05, severity=8.0)
    assert np.array_equal(a, b)


def test_complexity_benchmark_dispatches_group128_asym_quantize(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify benchmark() dispatches group128_asym quantize phase to quantize_groupwise_asym."""
    import src.complexity as exp

    called: list[str] = []
    orig_asym = exp.quantize_groupwise_asym

    def spy_asym(*args, **kwargs):
        called.append("group128_asym")
        return orig_asym(*args, **kwargs)

    monkeypatch.setattr(exp, "quantize_groupwise_asym", spy_asym)
    settings = {
        "seed": 23,
        "quantization": {"group_size": 128, "aciq_iterations": 16},
        "bits": 4,
        "chunk": 4096,
        "repeats": 1,
    }
    rows = exp.benchmark(("group128_asym", "quantize", 256, settings))
    assert len(rows) == 1
    assert called == ["group128_asym"]


def test_bfloat16_bits_round_to_nearest_even() -> None:
    """BF16 keeps 7 fraction bits (ULP 2^-7 at 1): half-ULP ties go to the even neighbour, not down."""
    from src.quantize import bfloat16_bits

    x = np.array([1.0, 1 + 2**-8, 1 + 3 * 2**-8, 1 + 2**-8 + 2**-20, 1 + 2**-9, -(1 + 3 * 2**-8)], dtype=np.float32)
    assert bfloat16_bits(x).tolist() == [0x3F80, 0x3F80, 0x3F82, 0x3F81, 0x3F80, 0xBF82]
