"""Kiểm phần phân tích bốn thí nghiệm về hạn chế (H1–H12), nghiên cứu chọn ngưỡng và ngân sách."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core.config import Config
from src.core.io import read_numbers
from src.core.uncertainty import PairedDocuments, t_quantile
from src.experiments.threshold_choice import choose_from_subsets
from src.predictions.limits import grid_tables, split_rows
from src.predictions.limits_verdicts import chosen_thresholds

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = dict(bootstrap_samples=300, bootstrap_seed=5, confidence=0.95)


def _score(nll, tokens, mse=1.0):
    return dict(doc_stats=[dict(nll=float(a), tokens=int(t)) for a, t in zip(nll, tokens)], mse=mse, ppl=1.0, total_tokens=int(sum(tokens)))


def _rows(name: str) -> list[dict]:
    path = ROOT / "results" / "a3" / name
    if not path.exists():
        pytest.skip(f"{name} not generated yet; run scripts/run_all.py")
    return read_numbers(path)


@pytest.mark.parametrize("freedom, expected", [(1, 12.7062), (7, 2.3646), (30, 2.0423)])
def test_t_quantile_matches_the_printed_table(freedom, expected):
    assert t_quantile(0.975, freedom) == pytest.approx(expected, abs=2e-4)


def test_paired_documents_reject_other_token_counts():
    results = {"fp32_reference": _score([1, 2], [10, 20]), "a": _score([2, 4], [10, 20]), "b": _score([2, 4], [10, 21])}
    paired = PairedDocuments(results, ANALYSIS)
    assert paired.gap("a")[0] == pytest.approx(3 / 30)
    with pytest.raises(ValueError):
        paired.nll("b")


def test_three_parts_add_up_to_the_output_ratio():
    row = lambda method, size, place, corr, sse: dict(tensor="model.layers.0.mlp.up_proj.weight", method=method, kurtosis=3.0, sse=sse,
                                                      rest_total=size + place + corr, rest_size=size, rest_place=place, rest_correlation=corr)
    rows, summary = split_rows([row("group128_asym", 10, 2, 1, 5), row("sinq128", 9, -1, 0.5, 4), row("group128_quant", 12, 2, 1, 6)])
    sinq = next(r for r in rows if r["method"] == "sinq128")
    assert sinq["d_size"] + sinq["d_place"] + sinq["d_correlation"] == pytest.approx(sinq["output_ratio"] - 1)
    assert {(r["method"], r["projection"]) for r in summary} >= {("sinq128", "all"), ("sinq128", "up_proj")}


def test_grid_pairs_use_the_spread_between_grids():
    rng, tokens = np.random.default_rng(3), np.full(20, 100)
    base = rng.normal(200, 5, 20)
    part = lambda shift: {"evaluation": {"fp32_reference": _score(base, tokens), "base": _score(base + shift, tokens),
                                         **{f"grid_{i}": _score(base + shift + noise, tokens) for i, noise in enumerate(rng.normal(0, 0.5, 8))}}}
    _, noise, pairs = grid_tables({"sinq128": part(5), "group128_asym": part(20), "group128_quant": part(21)}, ANALYSIS)
    first = pairs[0]
    assert (first["first"], first["second"]) == ("sinq128", "group128_asym")
    assert first["cross_lower"] == 64 and first["t_low"] < first["mean"] < first["t_high"] < 0
    assert all(r["grids"] == 8 and r["sd"] > 0 for r in noise)


def test_choice_from_documents_finds_the_clear_winner():
    tokens = np.full(10, 100.0)
    nll = np.stack([np.full(10, 30.0), np.full(10, 20.0)])
    rows = choose_from_subsets([0.99, 1.0], nll, tokens, dict(seed=1, draws=50, documents=[1, 3]))
    assert all(r["share"] == (r["percentile"] == 1.0) and r["mean_regret"] == 0 for r in rows)


def test_chosen_threshold_is_the_lowest_on_validation():
    scores = [dict(study="thresholds_choose", variant="sinq128@99.95", dnll=0.2), dict(study="thresholds_choose", variant="sinq128@100", dnll=0.1)]
    assert chosen_thresholds(scores) == {"sinq128": 1.0}


def test_saved_split_adds_up_for_every_matrix():
    rows = _rows("limits_split.csv")
    assert len(rows) == 2 * 196
    assert max(abs(r["d_size"] + r["d_place"] + r["d_correlation"] - r["output_ratio"] + 1) for r in rows) < 1e-6


def test_moving_the_error_keeps_the_weight_mse():
    scores = {r["variant"]: r for r in _rows("limits_scores.csv") if r["study"] == "output_split"}
    moved = [r["mse"] for name, r in scores.items() if name.startswith("error_perm")]
    assert len(moved) == 3 and np.allclose(moved, scores["sinq128"]["mse"], rtol=1e-6)


def test_every_limit_prediction_has_a_verdict_and_the_bounds_are_the_published_ones():
    assert [r["experiment"] for r in _rows("limits_verdicts.csv")] == [f"H{i}" for i in range(1, 13)]
    text = (ROOT / "report/du_doan_han_che.md").read_text(encoding="utf-8")
    criteria = Config.load(ROOT / "config.yaml")["limits_criteria"]
    printed = [*criteria["h5_mean"], *criteria["h7_sd"], criteria["h2_lost_share"], criteria["h9_gap"]]
    assert all(f"{v:g}".replace(".", ",").replace("-", "−") in text for v in printed)
    assert f'{criteria["h6_grids"]}/8' in text


def test_budget_covers_every_saved_gpu_run():
    rows = {r["plan"]: r["seconds"] for r in _rows("budget.csv")}
    assert rows["every GPU run of the project"] == pytest.approx(sum(r["gpu_function_seconds"] for r in read_numbers(ROOT / "results/gpu_runs.csv")))


def test_every_new_result_row_names_an_owner():
    """Lỗi từng gặp: nhãn không mang tên phương án làm ``run_all.py`` dừng ở bước ghép."""
    from src.reporting.result_rows import limits_rows
    config = Config.load(ROOT / "config.yaml")
    score = lambda name: dict(variant=name, where="x", study="y", tokens=1, dnll=0.1, dnll_low=0.0, dnll_high=0.2, mse=1e-5)
    rows = limits_rows(config, [score(n) for n in ("minmax@100", "sinq128@99.95", "group128_asym", "error_perm_601")],
                       [dict(method="group128_quant", grid="base", tokens=1, dnll=0.1, mse=1e-5)])
    assert [r["phuong_an"] for r in rows] == ["minmax/INT4/p100", "sinq128/INT4/p9995", "group128_asym/INT4", "sinq128/INT4/error_perm_601",
                                              "group128_quant/INT4/base"]
    assert [r["ghi_chu"].split(";")[0] for r in rows] == ["ThanhVien1", "ThanhVien3", "ThanhVien2", "ThanhVien3", "ThanhVien4"]
