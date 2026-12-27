"""Numerical checks: strategy registry, hand-computed cases for every grid, Group128/Asym properties, interval width."""
from __future__ import annotations

import numpy as np
import pytest

from src.quant.quantize import quantize_groupwise_asym
from src.quant.strategy import ThresholdRequest


def test_build_all_strategies_has_four_canonical_methods() -> None:
    """Verify the canonical four A3 strategies (one per team member)."""
    from pathlib import Path

    from src.core.config import Config
    from src.quant.strategies import build_all_strategies

    cfg = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
    assert tuple(build_all_strategies(cfg["quantization"])) == (
        "minmax",
        "group128_quant",
        "group128_asym",
        "sinq128",
    )

def test_per_tensor_hand_case_ties_and_code_limits() -> None:
    """INT4, c = 7, so s = 1: ties go to even, 8.4 is clipped to 7 and -9 to -7 (code -8 is never used)."""
    from src.quant.quantize import quantize_tensor

    values = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 8.4, -9.0])
    result = quantize_tensor(values, bits=4, threshold=7.0)
    np.testing.assert_array_equal(result.restored, [0, 2, 2, 0, -2, 7, -7])
    assert result.breakdown.mse_clip == pytest.approx((1.4**2 + 2**2) / 7, rel=1e-12)
    assert result.breakdown.mse_round == pytest.approx(5 * 0.25 / 7, rel=1e-12)


def test_asym_hand_case_zero_point_and_ties() -> None:
    """INT4 group on [-5.6, 9.4]: s = 15/15 = 1, -lo/s = 5.6 so z = 6 and the grid covers [-6, 9].

    9.4 is clipped to 9; 0.5 + 6 = 6.5 -> 6 -> 0 and 1.5 + 6 = 7.5 -> 8 -> 2 (ties to even); -5.6 -> -6.
    """
    from src.quant.quantize import quantize_groupwise_asym

    values = np.array([-5.6, 9.4, 0.5, 1.5])
    result = quantize_groupwise_asym(values, 4, 4)[0]
    np.testing.assert_allclose(result.restored, [-6, 9, 0, 2], atol=1e-12)
    assert result.breakdown.mse_clip == pytest.approx(0.4**2 / 4, rel=1e-9)


@pytest.mark.parametrize("sign, code_of_zero", ((1, 0), (-1, 15)))
def test_asym_grid_contains_zero_when_a_group_has_one_sign(sign, code_of_zero) -> None:
    """Weights in [1, 2]: the grid runs from 0 to 2 with step 2/15, not from 1 to 2, and nothing is clipped."""
    values = sign * np.linspace(1.0, 2.0, 128)
    result, scales, zero_points = quantize_groupwise_asym(values, 4, 128)
    assert scales[0] == pytest.approx(2 / 15, rel=1e-15) and zero_points[0] == code_of_zero
    assert result.breakdown.mse_clip == pytest.approx(0, abs=1e-30)
    assert np.max(np.abs(values - result.restored)) <= scales[0] / 2 * (1 + 1e-12)


def test_asym_percentile_splits_the_clipped_mass_between_both_tails() -> None:
    """-50..50 at p = 0.9 keeps quantiles 0.05 and 0.95, i.e. [-45, 45]: s = 90/15 = 6, z = rint(7.5) = 8, grid [-48, 42]."""
    from src.quant.quantize import quantize_groupwise_asym

    restored = quantize_groupwise_asym(np.linspace(-50.0, 50.0, 101), 4, 101, percentile=0.9)[0].restored
    np.testing.assert_allclose([restored.min(), restored.max()], [-48, 42], atol=1e-9)


def test_document_intervals_have_the_stated_confidence() -> None:
    """With equal token counts the 95% interval of the mean is close to +-1.96 SD/sqrt(n); 90% would be 16% shorter."""
    from src.core.uncertainty import ratio_interval

    n, tokens = 400, np.full(400, 10.0)
    diff = np.random.default_rng(5).normal(0.0, 1.0, n)
    expected = 2 * 1.96 * diff.std() / np.sqrt(n) / 10
    _, low, high = ratio_interval(diff, tokens, 4000, 0.95, np.random.default_rng(3))
    assert high - low == pytest.approx(expected, rel=0.06)


def test_group128_hand_computed_two_groups() -> None:
    """TV4 hand case: G=4, INT4 (Q=7), scales 1/7 and 2/7, ties round half to even.

    Group 1 = [1/7, -1, 0.5, 0]: 0.5*7 = 3.5 -> 4, error 1/14.
    Group 2 = [2, 0.3, -1, 2/7]: 0.3*3.5 = 1.05 -> 1, error 1/70; -1*3.5 = -3.5 -> -4, error 1/7.
    SSE_round = 1/196 + 1/4900 + 1/49 = 126/4900, MSE = 126/39200; no clipping.
    """
    from src.quant.quantize import quantize_groupwise_numpy

    values = np.array([1 / 7, -1, 0.5, 0, 2, 0.3, -1, 2 / 7])
    result, scales = quantize_groupwise_numpy(values, bits=4, group_size=4)
    np.testing.assert_allclose(scales, [1 / 7, 2 / 7], rtol=1e-15)
    np.testing.assert_array_equal(result.codes, [1, -7, 4, 0, 7, 1, -4, 1])
    assert result.breakdown.mse_clip == 0.0
    assert result.breakdown.mse_round == pytest.approx(126 / 39200, rel=1e-12)


def test_group128_asym_integer_zp_preserves_zero_and_beats_fixture_mse() -> None:
    """Verify Group128Asym uses integer zero-point (Q(0)==0), excludes tail padding, and cuts INT4 MSE >30%."""
    from pathlib import Path

    from src.core.config import Config
    from src.experiments.fixture import fixture
    from src.quant.tv2_group128_asym import Group128Asym
    from src.quant.tv4_group128 import Group128Quant

    rng = np.random.default_rng(99)
    x = rng.uniform(-0.3, 0.7, size=128 * 2 + 17)
    x[5] = 0.0
    x[-1] = 0.0
    asym = Group128Asym(group_size=128)
    res, _scales, zps = asym.quantize_for_storage(ThresholdRequest(x, bits=4))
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


def test_modal_entry_points_are_available() -> None:
    """README commands name these local entry points of scripts/run_modal.py."""
    pytest.importorskip("modal")
    from scripts import run_modal

    assert all(callable(getattr(run_modal, name)) for name in ("prepare", "study", "tiles"))


def test_groupwise_edge_cases_and_synthetic_generator() -> None:
    """Verify empty inputs, invalid parameters, and SyntheticGenerator determinism."""
    from src.core.synthetic import SyntheticGenerator
    from src.quant.quantize import quantize_groupwise, quantize_groupwise_asym

    empty = np.array([], dtype=np.float64)
    res_sym, scales_sym = quantize_groupwise(empty, bits=4, group_size=128)
    assert res_sym.breakdown.n == 0 and scales_sym.size == 0
    res_asym, scales_asym, zps_asym = quantize_groupwise_asym(empty, bits=4, group_size=128)
    assert res_asym.breakdown.n == 0 and scales_asym.size == 0 and zps_asym.size == 0

    with pytest.raises(ValueError, match="Group size"):
        quantize_groupwise(np.ones(4), bits=4, group_size=0)
    with pytest.raises(ValueError, match="Unsupported bit-width"):
        quantize_groupwise_asym(np.ones(4), bits=3, group_size=4)

    a, b, other = (SyntheticGenerator.laplace_sample(seed, 256) for seed in (23, 23, 24))
    assert all(np.array_equal(x, y) for x, y in zip(a, b)) and not np.array_equal(a[0], other[0])


def test_complexity_benchmark_dispatches_group128_asym_quantize(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify benchmark() dispatches group128_asym quantize phase to quantize_groupwise_asym."""
    import src.experiments.complexity as exp

    called: list[str] = []
    orig_asym = exp.quantize_groupwise_asym

    def spy_asym(*args, **kwargs):
        called.append("group128_asym")
        return orig_asym(*args, **kwargs)

    monkeypatch.setattr(exp, "quantize_groupwise_asym", spy_asym)
    settings = {
        "seed": 23,
        "quantization": {"group_size": 128},
        "bits": 4,
        "chunk": 4096,
        "repeats": 1,
    }
    rows = exp.benchmark(("group128_asym", "quantize", 256, settings))
    assert len(rows) == 1
    assert called == ["group128_asym"]


def test_bfloat16_bits_round_to_nearest_even() -> None:
    """BF16 keeps 7 fraction bits (ULP 2^-7 at 1): half-ULP ties go to the even neighbour, not down."""
    from src.quant.quantize import bfloat16_bits

    x = np.array([1.0, 1 + 2**-8, 1 + 3 * 2**-8, 1 + 2**-8 + 2**-20, 1 + 2**-9, -(1 + 3 * 2**-8)], dtype=np.float32)
    assert bfloat16_bits(x).tolist() == [0x3F80, 0x3F80, 0x3F82, 0x3F81, 0x3F80, 0xBF82]


def test_minmax_strategy_edge_cases_and_sign_symmetry() -> None:
    """TV1 MinMax: zero tensor, all-negative tensor, zero clipping on INT4/INT8, and sign symmetry."""
    from src.quant.tv1_minmax import MinMax

    strategy = MinMax()
    zeros = np.zeros(8, dtype=np.float64)
    assert strategy.select(ThresholdRequest(zeros, bits=4)) == 0.0
    zero_res = strategy.quantize(ThresholdRequest(zeros, bits=4))
    np.testing.assert_array_equal(zero_res.restored, zeros)
    assert zero_res.breakdown.mse_total == 0.0 and zero_res.breakdown.mse_clip == 0.0

    neg = np.array([-4.0, -2.0, -1.0, -0.5, -0.25], dtype=np.float64)
    assert strategy.select(ThresholdRequest(neg, bits=4)) == 4.0
    for bits in (4, 8):
        res_neg = strategy.quantize(ThresholdRequest(neg, bits=bits))
        res_pos = strategy.quantize(ThresholdRequest(-neg, bits=bits))
        assert res_neg.breakdown.mse_clip == 0.0
        assert res_neg.breakdown.identity_residual < 1e-15
        assert res_neg.breakdown.mse_total == pytest.approx(res_pos.breakdown.mse_total, rel=1e-15)


def test_rounding_bounds_gamma_and_fp32_dequant_hand_case() -> None:
    """TV1 rounding bounds: Higham gamma_n formula and FP32 dequantization within 2u + u^2."""
    from pathlib import Path

    from src.core.config import Config
    from src.experiments.rounding_bounds import U32, U64, fp32_dequant_bounds, gamma

    assert gamma(10, U64) == pytest.approx(10 * U64 / (1.0 - 10 * U64), rel=1e-15)
    assert gamma(2**50) == pytest.approx(1 / 7, rel=1e-15)  # n·u = 1/8, so the denominator counts
    assert (U32, U64) == (np.finfo(np.float32).eps / 2, np.finfo(np.float64).eps / 2)  # a looser unit would hide errors
    cfg = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
    values = np.random.default_rng(17).laplace(scale=0.05, size=256)
    rows = list(fp32_dequant_bounds(cfg, [(dict(tensor="hand_test"), values)]))
    assert len(rows) == 6
    assert {r["granularity"] for r in rows} == {"tensor", "group", "group_asym"}
    assert all(r["violations"] == 0 and r["max_diff_over_bound"] <= 1.0 for r in rows)


def test_budget_plan_and_document_subsampling() -> None:
    """TV1 budget helpers: plan shares against one-tenth budget and full-set subsampling determinism."""
    from src.experiments.budget import INT4, document_rows, plan_rows

    tokens = [100, 150, 200, 250]
    rates = {"fp32_reference": 2.0, "sinq128_int4": 2.1, "group128_asym_int4": 2.2,
             "group128_quant_int4": 2.35, "minmax_int4": 2.8}
    evaluation = {
        name: {
            "elapsed_s": 10.0 + idx,
            "doc_stats": [{"tokens": t, "nll": t * rate} for t in tokens],
        }
        for idx, (name, rate) in enumerate(rates.items())
    }
    plans = {row["plan"]: row for row in plan_rows(1000.0, evaluation)}
    assert plans["one tenth of it"]["seconds"] == pytest.approx(100.0)
    assert plans["one tenth of it"]["share_of_tenth"] == pytest.approx(1.0)
    expected_five = sum(evaluation[name]["elapsed_s"] for name in ("fp32_reference", *INT4))
    assert plans["FP32 and four INT4, 62 documents"]["seconds"] == pytest.approx(expected_five)

    settings = {"seed": 11, "draws": 40, "documents": [len(tokens)]}
    first = document_rows(evaluation, settings)
    second = document_rows(evaluation, settings)
    assert first == second
    assert len(first) == 2
    assert all(r["token_share"] == pytest.approx(1.0) and r["right_sign"] == 1.0 and r["sd"] == pytest.approx(0.0, abs=1e-15)
               for r in first)


def test_result_rows_labels_and_percentile_tags() -> None:
    """TV1 result_rows label helpers preserve canonical method names and variant tags."""
    from src.reporting.result_rows import percentile_tag, source_label

    assert percentile_tag(1.0) == "p100"
    assert percentile_tag(0.9975) == "p9975"
    assert source_label("group128_p9975", 4, "clip") == "group128_quant/INT4/p9975_clip"
    assert source_label("sinq64", 4, "full") == "sinq128/INT4/g64_full"
    assert source_label("group64_asym", 4, "round") == "group128_asym/INT4/g64_round"


def test_sinq_rounding_bounds_rescaling_and_fp32_dequant() -> None:
    """TV1 SINQ128 rounding bounds: rescaling_term, tile_identity, and sinq_dequant_bounds within (1+u)^4 - 1."""
    from pathlib import Path

    from src.core.config import Config
    from src.experiments.rounding_bounds import U64, rescaling_term, sinq_dequant_bounds, tile_identity
    from src.quant.tv3_sinq import quantize_sinq

    cfg = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
    tile = np.random.default_rng(29).laplace(scale=0.04, size=(16, 128))
    rms = float(np.sqrt(np.mean(tile**2)))
    sinq_row = {**quantize_sinq(tile, 4, 128).result.breakdown.to_row(),
                "tensor": "t0", "bits": 4, "granularity": "sinq"}
    assert rescaling_term(sinq_row, rms) == pytest.approx(
        4 * U64 * np.sqrt(sinq_row["mse_total"]) * (rms + np.sqrt(sinq_row["mse_total"])), rel=1e-15
    )
    summary = list(tile_identity([sinq_row], {"t0": rms}))
    assert len(summary) == 1 and summary[0]["violations"] == 0 and summary[0]["max_residual_over_bound"] <= 1.0

    dequant_rows = list(sinq_dequant_bounds(cfg, [(dict(tensor="t0", rows=16), tile.ravel())]))
    assert len(dequant_rows) == 2
    assert all(r["granularity"] == "sinq" and r["violations"] == 0 and r["max_diff_over_bound"] <= 1.0
               for r in dequant_rows)
