"""Checks of the P99.9 study (src/gpu/threshold_mechanism.py) on small arrays with known answers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core.config import Config
from src.core.io import aligned, read_csv_rows, save_table
from src.gpu.threshold_mechanism import group_thresholds, job_groups, job_label, local_groups, restored_for

ROOT = Path(__file__).resolve().parents[1]
W = np.random.default_rng(3).laplace(size=(8, 256))


def apply(**job):
    return restored_for(job, "model.layers.0.mlp.down_proj.weight", 0, W, 4, 128)


def test_labels_are_unique_and_parts_share_the_protocol():
    jobs = [job for group in job_groups(Config.load(ROOT / "config.yaml")).values() for job in group]
    assert len({job_label(j) for j in jobs}) == len(jobs) == 6 + 1 + 1 + 4 + 7 + 4 + 4


def test_factor_one_is_p100_and_other_factors_scale_the_step():
    assert np.array_equal(apply(kind="factor", factor=1.0), apply(kind="full", percentile=1.0))
    peak = group_thresholds(W, 1.0, 128)
    codes = apply(kind="factor", factor=0.99).reshape(-1, 128) / (0.99 * peak[:, None] / 7)
    assert np.allclose(codes, np.rint(codes)) and np.abs(codes).max() < 7.001


def test_exact_top_changes_only_the_largest_weight_of_each_group():
    full, exact = (apply(kind=k, percentile=0.999).reshape(-1, 128) for k in ("full", "exact_top"))
    flat = W.reshape(-1, 128)
    top = np.abs(flat).argmax(axis=1)
    rows = np.arange(len(flat))
    assert np.array_equal(exact[rows, top], flat[rows, top])
    assert (full != exact).sum() == len(flat)


def test_shuffled_steps_keep_the_ratio_distribution_but_not_the_pairing():
    peak = group_thresholds(W, 1.0, 128)
    ratio = group_thresholds(W, 0.999, 128) / peak
    order = np.random.default_rng([501, 0]).permutation(len(peak))
    assert not np.array_equal(order, np.arange(len(peak)))
    restored = apply(kind="shuffled", percentile=0.999, seed=501).reshape(-1, 128)
    codes = restored / (peak * ratio[order] / 7)[:, None]
    assert np.allclose(codes, np.rint(codes))


def test_projection_job_touches_only_the_named_projection():
    assert np.array_equal(apply(kind="projection", percentile=0.999, projection="q_proj"), apply(kind="full", percentile=1.0))
    assert np.array_equal(apply(kind="projection", percentile=0.999, projection="down_proj"), apply(kind="full", percentile=0.999))


def test_layer_jobs_split_the_projection_job():
    full, p100 = apply(kind="full", percentile=0.999), apply(kind="full", percentile=1.0)
    assert np.array_equal(apply(kind="layer", percentile=0.999, projection="down_proj", layer=0), full)
    assert np.array_equal(apply(kind="layer", percentile=0.999, projection="down_proj", layer=10), p100)
    assert np.array_equal(apply(kind="except", percentile=0.999, projection="down_proj", layer=None), p100)
    assert np.array_equal(apply(kind="except", percentile=0.999, projection="down_proj", layer=2), full)
    jobs = [job for part in local_groups(Config.load(ROOT / "config.yaml")).values() for job in part]
    assert len({job_label(j) for j in jobs}) == len(jobs) == 28 + 2


def test_gram_identity_used_for_the_real_input_error():
    x = np.random.default_rng(4).normal(size=(500, 256))
    error = W - apply(kind="full", percentile=1.0)
    assert np.isclose(((error @ (x.T @ x)) * error).sum(), ((x @ error.T) ** 2).sum())


def test_save_table_refuses_rows_with_other_columns(tmp_path):
    with pytest.raises(ValueError, match="differs in columns"):
        save_table(tmp_path / "t.csv", [{"a": 1}, {"a": 2, "b": 3}])


def test_snapshot_reproduces_the_registered_verdicts():
    from src.predictions.mechanism import load_snapshot, variant_table

    config = Config.load(ROOT / "config.yaml")
    rows = {r["variant"]: r for r in variant_table(config, load_snapshot(config))[0]}
    gap = rows["p99.9_full"]
    assert rows["p100_full"]["gap_to_p100"] == 0
    assert 0 < gap["gap_low"] < gap["gap_to_p100"] < gap["gap_high"]
    # The k-rule run of 8 December measured the same pair in another container.
    old = next(r for r in read_csv_rows(ROOT / "results/a3/source_contrasts.csv")
               if "99.9" in r["contrast"] or "p999" in r["contrast"])
    assert np.isclose(gap["gap_to_p100"], float(old["point"]), atol=1e-4)


def test_aligned_rows_keep_every_value(tmp_path):
    rows = aligned([{"a": 1}, {"a": 2, "b": 3}])
    save_table(tmp_path / "t.csv", rows)
    assert read_csv_rows(tmp_path / "t.csv") == [{"a": "1", "b": ""}, {"a": "2", "b": "3"}]


def test_shuffle_check_reproduces_the_small_sample_tables():
    """Runs 0, 0, 2, 2: mean 1, SD 2/sqrt(3). Table values at 3 df: chi2 0.2158 and 9.3484; t(0.95) = 2.3534."""
    from src.predictions.mechanism import shuffle_check

    sd = 2 / np.sqrt(3)
    runs = [dict(kind="shuffled", variant=f"s{i}", gap_to_p100=v) for i, v in enumerate((0.0, 0.0, 2.0, 2.0))]
    gap = 1 + 2.3534 * sd * np.sqrt(1.25)
    row = shuffle_check(runs + [dict(kind="full", variant="p99.9_full", gap_to_p100=gap)])[0]
    assert row["sd"] == pytest.approx(sd)
    assert row["sd_low"] == pytest.approx(sd * np.sqrt(3 / 9.3484), rel=1e-4)
    assert row["sd_high"] == pytest.approx(sd * np.sqrt(3 / 0.2158), rel=1e-3)
    assert row["p_one_sided"] == pytest.approx(0.05, abs=1e-4)
