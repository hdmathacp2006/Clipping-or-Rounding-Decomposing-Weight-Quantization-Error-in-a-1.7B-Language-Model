"""Controls of the counter-experiments: the loss of SINQ128 comes from the column scale, and each switching point is bracketed."""
from pathlib import Path

import numpy as np
import pytest

from src.core.config import Config
from src.core.io import read_numbers
from src.experiments.reversal_controls import crossing, input_weighted_ratio, moved_to_wide
from src.experiments.sinq_balance import step_ratio
from src.experiments.sinq_reversal import spiked_tile
from src.quant.quantize import quantize_groupwise_asym
from src.quant.tv3_sinq import quantize_sinq

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Config.load(ROOT / "config.yaml")


def _rows(name):
    path = ROOT / "results/a3" / name
    if not path.exists():
        pytest.skip(f"{name} not generated yet; run scripts/run_all.py")
    return read_numbers(path)


def _tiles():
    quiet, narrow = (spiked_tile(11, (512, 128), 64, 4.0, a) for a in (0.0, 8.0))
    return quiet, narrow, moved_to_wide(narrow, quiet, 64)


def test_moving_the_spike_changes_only_its_column():
    quiet, narrow, wide = _tiles()
    assert (wide != quiet).sum() == (narrow != quiet).sum() == 512
    assert np.array_equal(wide[:, 64:], quiet[:, 64:]) and np.array_equal(narrow[:, :64], quiet[:, :64])
    np.testing.assert_array_equal(wide.sum(axis=1) - quiet.sum(axis=1) != 0, np.ones(512, dtype=bool))
    assert set(np.abs(wide[wide != quiet])) == {8.0}


def test_same_spike_loses_in_a_narrow_column_and_wins_in_a_wide_one():
    _, narrow, wide = _tiles()
    ratio = lambda tile: quantize_sinq(tile, 4).result.breakdown.mse_total / quantize_groupwise_asym(tile, 4, 128)[0].breakdown.mse_total
    assert ratio(narrow) > 2 and ratio(wide) < 0.8


def test_input_weight_changes_the_ratio_by_hand():
    """r = (1, 1), t = (1, 3), Asym steps (2, 2): equal inputs give (1 + 9)/2/4 = 1.25; all the energy on t = 1 gives 1/4, on t = 3 gives 9/4."""
    row, col, asym = np.ones(2), np.array([1.0, 3.0]), np.full(2, 2.0)
    assert input_weighted_ratio(row, col, asym, np.ones(2)) == pytest.approx(1.25) == step_ratio((row, col), asym)
    assert input_weighted_ratio(row, col, asym, np.array([1.0, 0.0])) == pytest.approx(0.25)
    assert input_weighted_ratio(row, col, asym, np.array([0.0, 5.0])) == pytest.approx(2.25)


def test_crossing_interpolates_and_reports_a_missing_switch():
    groups, saved = np.array([0.2, 0.4, 0.8]), np.array([0.6, 0.5, 0.1])
    assert crossing(groups, saved, 0.3) == pytest.approx(0.6)
    assert np.isnan(crossing(groups, saved, 0.05)) and np.isnan(crossing(groups, saved, 0.9))


def test_saved_controls_isolate_the_column_scale():
    """Holds for any seed: without the column scale nothing changes, with it alone the whole change comes back."""
    alone = {r["scales"]: r["relative_change"] for r in _rows("reversal_controls.csv") if r["placement"] == "narrow" and r["height"] == 8}
    assert alone["row_only"] == 0 and alone["col_only"] == pytest.approx(alone["both"], rel=1e-9)


def test_saved_controls_support_the_sentences_of_section_6(submitted_run):
    rows = _rows("reversal_controls.csv")
    narrow = {r["height"]: r["winner"] for r in rows if (r["placement"], r["scales"]) == ("narrow", "both")}
    assert {h for h, winner in narrow.items() if winner == "group128_asym"} == {3, 4, 8, 16, 24}
    assert {h for h, winner in narrow.items() if winner == "sinq128"} == {0, 1, 2, 32}
    assert all(r["winner"] == "sinq128" for r in rows if r["placement"] == "wide")


def test_saved_switching_points_are_ordered_and_bracketed(submitted_run):
    even = [r["groups_at_break_even"] for r in _rows("outlier_break_even.csv")]
    assert even == sorted(even) and all(r["ci_low"] < r["groups_at_break_even"] < r["ci_high"] for r in _rows("outlier_break_even.csv"))
    assert max(r["groups_hit"] for r in _rows("tiles_outlier_groups.csv")) < 0.1 * even[0]
    power = {r["input_power"]: r for r in _rows("input_power.csv")}
    assert all(r["sign_correct"] == r["tiles"] for r in power.values())
    assert power[-2]["sinq_higher"] < 5 and power[2]["sinq_higher"] > 16
