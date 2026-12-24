"""The switching trait of the decision table and the replayed timing controls."""
from pathlib import Path

import numpy as np
import pytest

from src.block_studies import bit_penalty, predicted_asym_ratio, switch_point, switch_summary, switch_sweep
from src.config import Config
from src.io import read_csv_rows

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Config.load(ROOT / "config.yaml")


def test_switch_point_solves_the_step_size_formula():
    d = switch_point(8, 128)
    assert 0.03 < d < 0.05
    assert predicted_asym_ratio(d, 8) == pytest.approx(bit_penalty(128))
    assert switch_point(4, 128) == 0.0  # 15 intervals against 14 already repay 0.0625 bit


def test_formula_equals_the_ratio_of_squared_steps():
    # hi = 3, lo = -1: symmetric step 3/127, asymmetric step 4/255, off-centre |3 - 1| / 4
    assert predicted_asym_ratio(0.5, 8) == pytest.approx(((4 / 255) / (3 / 127)) ** 2)


def test_forced_off_centre_flips_the_int8_winner_on_synthetic_groups():
    values = np.random.default_rng(8).laplace(size=256 * 128)
    rows = switch_sweep(CONFIG, [({"tensor": "synthetic"}, values)])
    summary = {(r["bits"], r["off_centre"]): r for r in switch_summary(CONFIG, rows)}
    assert summary[8, 0]["blocks_paying_back"] == 0
    assert summary[8, 0.1]["blocks_paying_back"] == 1
    assert summary[4, 0.1]["blocks_paying_back"] == 1


def test_real_blocks_switch_between_the_neighbours_of_the_predicted_point():
    path = ROOT / "results/a3/switch_summary.csv"
    if not path.exists():
        pytest.skip("run scripts/run_all.py first")
    int8 = {float(r["off_centre"]): int(r["blocks_paying_back"]) for r in read_csv_rows(path) if r["bits"] == "8"}
    point = switch_point(8, 128)
    assert all(n <= 1 for d, n in int8.items() if d < point)
    assert all(n == 21 for d, n in int8.items() if d > point)


def test_every_saved_timing_run_reports_its_verdict():
    path = ROOT / "results/tv3/report_run/timing_verdicts_all_runs.csv"
    if not path.exists():
        pytest.skip("run scripts/run_all.py first")
    rows = read_csv_rows(path)
    assert len({r["run"] for r in rows}) == 7 and {r["experiment"] for r in rows} == {"E11", "E12"}


def test_no_repeat_of_the_outlier_study_reverses_a_winner():
    """Section 6.2: ten fresh seed ranges may turn a boundary point inconclusive, never flip it."""
    path = ROOT / "results/a3/seed_check.csv"
    if not path.exists():
        pytest.skip("run scripts/run_all.py first")
    rows = read_csv_rows(path)
    assert rows and all(int(r["same"]) + int(r["uncertain"]) >= int(r["repeats"]) for r in rows)
