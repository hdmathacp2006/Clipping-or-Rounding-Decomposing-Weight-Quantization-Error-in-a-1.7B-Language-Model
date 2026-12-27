"""Checks of the intervals: the two sources of variation, the order of the documents, and the claims of section 7 on the saved tables."""
from pathlib import Path

import numpy as np
import pytest

from src.core.config import Config
from src.core.io import read_numbers
from src.core.uncertainty import order_dependence, plasmode_hits, ratio_interval, source_errors, two_source_coverage, two_source_interval

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = dict(Config.load(ROOT / "config.yaml")["analysis"], coverage_trials=200, coverage_bootstrap_samples=300, bootstrap_samples=2000)


def _rows(name):
    path = ROOT / "results" / name
    if not path.exists():
        pytest.skip(f"{name} not generated yet; run scripts/run_all.py")
    return read_numbers(path)


def test_two_source_interval_matches_the_direct_double_sum():
    rng = np.random.default_rng(1)
    difference, tokens = rng.normal(size=(3, 5)), rng.integers(1, 9, size=5).astype(float)
    grids, documents = rng.integers(3, size=(50, 3)), rng.integers(5, size=(50, 5))
    direct = [difference[g][:, d].sum() / (3 * tokens[d].sum()) for g, d in zip(grids, documents)]
    assert two_source_interval(difference, tokens, grids, documents, 0.95) == pytest.approx(tuple(np.quantile(direct, [0.025, 0.975])))


def test_source_errors_by_hand():
    """Two grids (means 1 and 3 per token) over two equal documents: mean 2, grid error sqrt(2)/sqrt(2) = 1, no document error."""
    assert source_errors(np.array([[1.0, 1.0], [3.0, 3.0]]), np.ones(2)) == pytest.approx((2.0, 1.0, 0.0))
    mean, by_grid, by_document = source_errors(np.array([[1.0, 3.0], [1.0, 3.0]]), np.ones(2))
    assert (mean, by_grid) == pytest.approx((2.0, 0.0)) and by_document == pytest.approx(1.0)


def test_identical_grids_reduce_to_the_document_interval():
    rng = np.random.default_rng(2)
    tokens, one = rng.integers(20, 60, size=40).astype(float), rng.normal(size=40)
    documents = np.random.default_rng(3).integers(40, size=(4000, 40))
    both = two_source_interval(np.repeat(one[None], 8, axis=0), tokens, rng.integers(8, size=(4000, 8)), documents, 0.95)
    _, low, high = ratio_interval(one, tokens, 4000, 0.95, np.random.default_rng(3))
    assert both == pytest.approx((low, high))


def test_document_interval_misses_grid_noise_and_the_two_source_interval_does_not():
    rng = np.random.default_rng(4)
    tokens = np.full(62, 50.0)
    difference = tokens * (0.1 + rng.normal(0, 0.05, 8)[:, None] + rng.normal(0, 0.05, 62)[None])
    hits, wide = two_source_coverage(difference, tokens, SETTINGS, rng)
    assert hits / 200 > 0.82 and wide / 200 > 0.90
    truth = difference.sum() / (8 * tokens.sum())
    missed = sum(not low <= truth <= high for _, low, high in (ratio_interval(d, tokens, 500, 0.95, rng) for d in difference))
    assert missed >= 4  # intervals built on one grid


def test_order_check_sees_neighbours_that_move_together():
    rng, tokens = np.random.default_rng(5), np.full(64, 10.0)
    alone = rng.normal(size=64)
    paired = np.repeat(rng.normal(size=16), 4)
    lag, p_value, blocks = order_dependence(paired, tokens, [4], 500, SETTINGS, rng)
    assert lag > 0.4 and p_value < 0.01 and blocks[4][2] > 1.4
    lag, p_value, blocks = order_dependence(alone, tokens, [4], 500, SETTINGS, rng)
    assert abs(lag) < 0.3 and p_value > 0.05 and 0.6 < blocks[4][2] < 1.4


def test_repeated_documents_lower_the_coverage():
    rng = np.random.default_rng(6)
    difference, tokens = rng.normal(0.1, 0.2, 62), np.ones(62)
    alone, _ = plasmode_hits(difference, tokens, 62, 1, 300, 300, 0.95, rng)
    repeated, _ = plasmode_hits(difference, tokens, 62, 4, 300, 300, 0.95, rng)
    assert alone / 300 > 0.88 > 0.75 > repeated / 300


def test_saved_wide_intervals_cover_more_than_the_plain_ones():
    """Holds for any seed: the interval with grid variation contains the plain one, so its coverage cannot be lower."""
    for r in _rows("a3/two_sources.csv"):
        assert r["wide_low"] <= r["both_low"] <= r["both_high"] <= r["wide_high"] and r["both_coverage"] <= r["wide_coverage"]


def test_saved_tables_support_section_7(submitted_run):
    two = {(r["bits"], r["first"], r["second"]): r for r in _rows("a3/two_sources.csv")}
    assert all(r["both_coverage"] < 0.95 < r["wide_coverage"] for r in two.values())
    for kind in ("both", "wide"):
        assert two[4, "sinq128", "group128_asym"][f"{kind}_high"] < 0
        assert two[8, "sinq128", "group128_asym"][f"{kind}_low"] < 0 < two[8, "sinq128", "group128_asym"][f"{kind}_high"]
        assert two[8, "group128_quant", "group128_asym"][f"{kind}_low"] > 0
    old = {(r["bits"], r["first"], r["second"]): r for r in _rows("a3/four_grid_pairs.csv")}
    pair = 4, "sinq128", "group128_asym"
    assert (two[pair]["both_low"], two[pair]["both_high"]) == (old[pair]["both_low"], old[pair]["both_high"])
    assert min(r["p_value"] for r in _rows("tv3/document_order.csv")) > 0.05


def test_saved_source_ratios_are_above_one_only_in_int4(submitted_run):
    rows = _rows("a3/source_ratio_grids.csv")
    assert all(r["ratio_low"] > 1 for r in rows if r["bits"] == 4)
    assert all(r["ratio_low"] in ("", None) or np.isnan(r["ratio_low"]) or r["ratio_low"] < 1 < r["ratio_high"] for r in rows if r["bits"] == 8)
