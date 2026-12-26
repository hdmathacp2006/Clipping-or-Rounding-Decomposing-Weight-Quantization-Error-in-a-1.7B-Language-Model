"""Checks of the helpers behind predictions E5-E14 (report/du_doan_E5_E14.md)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.experiments.block_data import load_blocks
from src.core.config import Config
from src.gpu.gpu_holdout import variant
from src.core.scoring import best_percentile, rank, spearman

ROOT = Path(__file__).resolve().parents[1]


def test_tie_rule_keeps_larger_percentile():
    # 1.0 and 1.0 + 1e-12 are equal under the 1e-10 tolerance: the larger percentile wins
    assert best_percentile({0.99: 1.0, 0.999: 1.0 + 1e-12, 1.0: 2.0}, 1e-10) == 0.999
    assert best_percentile({0.99: 1.0, 0.999: 1.0 + 1e-6}, 1e-10) == 0.99


def test_spearman_by_hand():
    assert np.allclose(rank(np.array([10.0, 30.0, 20.0, 20.0])), [1, 4, 2.5, 2.5])
    assert spearman(np.array([1.0, 2.0, 3.0]), np.array([3.0, 9.0, 27.0])) == 1.0
    assert spearman(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) == -1.0


def test_unclamped_round_only_matches_full_inside_the_range():
    values = np.random.default_rng(5).laplace(size=4096)
    full, _ = variant(values, 4, 0.999, 128, "full")
    clipped, _ = variant(values, 4, 0.999, 128, "clip_only")
    rounded, _ = variant(values, 4, 0.999, 128, "round_unbounded")
    inside = clipped == values
    assert np.array_equal(rounded[inside], full[inside])
    assert np.any(~inside) and not np.array_equal(rounded[~inside], full[~inside])


def test_holdout_blocks_are_the_preregistered_set():
    config = Config.load(ROOT / "config.yaml")
    blocks = load_blocks(config, config["holdout"]["blocks"])
    assert {m["layer"] for m, _ in blocks} == {3, 15, 24} and len(blocks) == 21
    for meta, values in blocks:
        assert meta["first_row"] == (meta["shape"][0] - 32) // 2 and values.size == 32 * meta["shape"][1]
