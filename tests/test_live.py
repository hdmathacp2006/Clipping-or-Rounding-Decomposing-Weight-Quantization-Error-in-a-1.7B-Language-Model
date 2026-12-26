"""Phần đo trực tiếp của sổ tay: chia việc cho nhiều GPU, đọc lại lượt đã lưu, và sổ tay không in bảng có sẵn."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest

from src.core.config import Config
from src.gpu import live
from src.predictions.four_methods import merged_scores
from src.quant.strategies import STRATEGY_NAMES

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Config.load(ROOT / "config.yaml")
NOTEBOOK = json.loads((ROOT / "Nhom01_DoAn.ipynb").read_text(encoding="utf-8"))
CODE = ["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "code"]


def test_every_live_variant_was_also_measured_on_the_a100():
    """Biến thể nào sổ tay đo cũng có lượt A100 trên đủ 62 tài liệu để đối chiếu."""
    jobs, saved = live.live_jobs(CONFIG, 4, STRATEGY_NAMES, 0.9975), merged_scores(CONFIG)
    assert len(jobs) == 12 and set(jobs) <= set(saved)


def test_first_documents_recomputes_ppl_by_hand():
    score = dict(mse=0.5, doc_stats=[dict(doc_index=0, nll=6.0, tokens=2), dict(doc_index=1, nll=2.0, tokens=2), dict(doc_index=2, nll=9.0, tokens=1)])
    part = live.first_documents(score, 2)
    assert part["ppl"] == pytest.approx(np.exp(2.0)) and part["total_tokens"] == 4 and part["mse"] == 0.5
    assert live.first_documents(score)["ppl"] == pytest.approx(np.exp(17 / 5))


def test_reference_gap_needs_the_same_documents():
    one = dict(doc_stats=[dict(doc_index=0, nll=10.0, tokens=3)])
    assert live.reference_gap(dict(doc_stats=[dict(doc_index=0, nll=10.1, tokens=3)]), one) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="different documents"):
        live.reference_gap(dict(doc_stats=[dict(doc_index=0, nll=10.0, tokens=4)]), one)


@pytest.mark.parametrize("devices", (["a"], ["a", "b"], ["a", "b", "c"]))
def test_devices_share_the_variants_and_keep_their_order(monkeypatch, devices):
    """Mỗi biến thể được đo đúng một lần, thứ tự kết quả không phụ thuộc số GPU; mốc FP32 lệch thì dừng."""
    seen, shift = [], {}

    class Fake:
        def __init__(self, config, assets, pilot, device, documents, batch_size):
            self.device = device

        def measure(self, jobs):
            seen.extend(jobs)
            stats = lambda nll: dict(ppl=1.0, mse=0.0, doc_stats=[dict(doc_index=0, nll=nll, tokens=1)])
            return {live.REFERENCE: stats(1.0 + shift.get(self.device, 0.0)), **{name: stats(value) for name, value in jobs.items()}}

    monkeypatch.setattr("src.gpu.scorer.Scorer", Fake)
    jobs = {f"v{i}": float(i + 2) for i in range(5)}
    out = live.measure(CONFIG, Path("."), jobs, 1, devices, 1)
    assert list(out) == [live.REFERENCE, *jobs] and sorted(seen) == sorted(jobs)
    assert all(out[name]["doc_stats"][0]["nll"] == value for name, value in jobs.items())
    if len(devices) > 1:
        shift["b"] = 1e-3
        with pytest.raises(ValueError, match="disagree"):
            live.measure(CONFIG, Path("."), jobs, 1, devices, 1)


def test_effect_rows_match_the_report_table():
    """Trên đủ 62 tài liệu, ΔNLL và CI trùng ``four_thresholds.csv`` mà báo cáo trích."""
    from src.core.io import read_numbers

    if CONFIG["seed"] != CONFIG["report_seed"]:
        pytest.skip("results of another seed")
    saved = merged_scores(CONFIG)
    names = [live.REFERENCE, *live.live_jobs(CONFIG, 4, (), 1.0)]
    expected = {r["method"]: r for r in read_numbers(ROOT / "results/a3/four_thresholds.csv") if r["bits"] == 4 and r["percentile"] == 1}
    for row in live.effect_rows({n: live.first_documents(saved[n]) for n in names}, CONFIG["analysis"]):
        want = expected[row["method"]]
        assert [row["dnll"], row["low"], row["high"]] == pytest.approx([want["dnll"], want["dnll_low"], want["dnll_high"]], rel=1e-9)


def test_notebook_computes_its_tables():
    """Sổ tay gọi hàm trong ``src``: không đọc bảng Markdown, không gọi ``run_all.py`` để in lại, mọi ô mã đúng cú pháp."""
    for source in CODE:
        ast.parse(source)
        assert ".md" not in source and "run_all" not in source and "bang_bao_cao" not in source
    text = "\n".join(CODE)
    for call in ("quantize_tensor(", "measure(", "threshold_curves", "counter_experiment", "benchmark(", "coverage_rows("):
        assert call in text, call
