"""Lượt đo bốn phương án: đủ ô, đúng ngưỡng, và INT8 chạy thật nhân ra đúng trọng số khôi phục."""
from pathlib import Path

import numpy as np
import pytest

from src.core.config import Config
from src.core.io import read_json, read_numbers
from src.gpu.four_methods import jobs_of, key, read_key, weight_job
from src.gpu.variants import restore
from src.predictions.format_timing import repeat_rows, speed_rows
from src.predictions.four_methods import load_folder

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Config.load(ROOT / "config.yaml")
W = np.random.default_rng(5).standard_t(4, size=(64, 256))


def test_plan_fills_every_missing_cell():
    """69 lượt, không trùng; tên biến thể đọc ngược lại được."""
    plan = jobs_of(CONFIG)
    names = [name for jobs in plan.values() for name in jobs]
    assert len(names) == len(set(names)) == 69
    assert all(read_key(name) == job for jobs in plan.values() for name, job in jobs.items())
    assert sum("/grid_" in name for name in names) == 5 * 8


def test_int4_optima_do_not_need_the_two_extra_minmax_thresholds():
    """MinMax được đo thêm P98 và P98,95; chỉ xét bảy mức chung của bốn phương án thì hai cực tiểu của nó vẫn ở chỗ cũ."""
    rows = [r for r in read_numbers(ROOT / "results/a3/four_thresholds.csv") if r["bits"] == 4]
    grid = {m: {r["percentile"] for r in rows if r["method"] == m} for m in {r["method"] for r in rows}}
    shared = set.intersection(*grid.values())
    assert len(shared) == 7 and grid["minmax"] - shared == {0.98, 0.9895}
    assert all(g == shared for m, g in grid.items() if m != "minmax")
    minmax = [r for r in rows if r["method"] == "minmax"]
    for metric in ("mse", "dnll"):
        everywhere = min(minmax, key=lambda r: r[metric])
        assert everywhere == min((r for r in minmax if r["percentile"] in shared), key=lambda r: r[metric])


def test_minmax_threshold_is_the_quantile_of_the_whole_matrix():
    """MinMax ở phân vị p: không trọng số nào vượt ngưỡng, và ngưỡng đúng là phân vị của |W|."""
    clipped = weight_job(CONFIG, "minmax", 4, "clip_only", 0.97)(0, "w", W)
    assert abs(clipped).max() == pytest.approx(np.quantile(abs(W), 0.97), rel=1e-12)
    assert np.array_equal(restore(CONFIG, "minmax", W, 4), restore(CONFIG, "minmax", W, 4, percentile=1.0))
    assert abs(restore(CONFIG, "minmax", W, 4, factors=[1.02])).max() == pytest.approx(1.02 * abs(W).max(), rel=1e-6)


@pytest.mark.parametrize("name", [key(m, b, k, 0.9975) for m in ("minmax", "group128_asym") for b in (4, 8)
                                  for k in ("full", "clip_only", "round_only")]
                         + [key("minmax", 4, "grid_701", 0.9895), key("sinq128", 8, "grid_702", 1.0)])
def test_every_kind_of_job_runs_on_torch(name):
    """Mã chạy trên GPU cho cùng trọng số với NumPy."""
    torch = pytest.importorskip("torch")
    job = read_key(name)
    actual = weight_job(CONFIG, **job)(0, "w", torch.as_tensor(W)).numpy()
    if not job["kind"].startswith("grid_"):
        assert actual == pytest.approx(weight_job(CONFIG, **job)(0, "w", W), abs=1e-9)
    assert 0 < ((actual - W) ** 2).mean() < (W**2).mean()


def test_int8_layer_multiplies_the_restored_weight():
    """Lớp INT8 giữ mã trên thiết bị, kết quả khớp phép nhân với trọng số khôi phục."""
    torch = pytest.importorskip("torch")
    from src.gpu.formats import int8_linear

    layer, x = int8_linear(CONFIG, torch.as_tensor(W)), torch.randn(3, 256, generator=torch.Generator().manual_seed(1))
    expected = x.double() @ torch.as_tensor(restore(CONFIG, "group128_quant", W, 8)).T
    assert layer.codes.dtype == torch.int8 and layer.codes.nbytes == W.size
    assert (layer(x.to(torch.bfloat16)).double() - expected).norm() / expected.norm() < 0.02


def _table(name: str) -> list[dict]:
    path = ROOT / "results/a3" / f"{name}.csv"
    if not path.exists():
        pytest.skip(f"{name}.csv not generated yet; run scripts/run_all.py")
    return read_numbers(path)


def test_saved_runs_cover_every_variant_except_the_declared_gap():
    """Mỗi phần đã lưu có đủ biến thể trên 62 tài liệu; phần thiếu phải khai trong bản kê, và dự đoán cần nó phải ghi là chưa đo."""
    folder = CONFIG.path("snapshots") / CONFIG["four_methods_runs"]["four_methods"]
    saved, planned = load_folder(folder), {p: set(j) for p, j in jobs_of(CONFIG).items()}
    missing = read_json(folder / "manifest.json").get("missing", [])
    assert set(saved) | set(missing) == set(planned) and not set(saved) & set(missing)
    assert {p: set(run["evaluation"]) - {"fp32_reference"} for p, run in saved.items()} == {p: planned[p] for p in saved}
    unscored = {r["experiment"] for r in _table("four_methods_verdicts") if r["verdict"] == "not_measured"}
    assert unscored == ({"M9", "M10"} if missing else set())
    assert all(len(score["doc_stats"]) == 62 for run in saved.values() for score in run["evaluation"].values())


def test_new_and_earlier_runs_agree_on_the_same_cell():
    """Group128 INT4 ở P100 đã chấm ở nhiều lượt; bản ghép giữ đúng số của lượt chính."""
    main = next(r for r in _table("four_thresholds") if (r["method"], r["bits"], r["percentile"]) == ("group128_quant", 4, 1.0))
    grid = next(r for r in _table("limits_grid_noise") if r["method"] == "group128_quant")
    assert main["dnll"] == pytest.approx(grid["base"], abs=2e-4)


def test_harm_of_the_two_sources_matches_the_first_analysis():
    """Bảng bốn phương án cho lại đúng số của ``source_harm.csv`` ở hai phương án đã đo trước."""
    old = {r["variant"]: r["dnll"] for r in _table("source_harm")}
    for r in _table("four_sources"):
        label = {"group128_quant": "group128", "sinq128": "sinq128"}.get(r["method"])
        if label:
            assert r["dnll_clip"] == pytest.approx(old[f"{label}_p9975_int{int(r['bits'])}_clip_only"], rel=1e-9)
            assert r["dnll_round"] == pytest.approx(old[f"{label}_p9975_int{int(r['bits'])}_round_only"], rel=1e-9)


def _fake_scorer(torch, limit: int = 99):
    """Scorer quanh một mô hình giả nhỏ; mô hình báo hết bộ nhớ khi lô lớn hơn ``limit``."""
    from types import SimpleNamespace

    from src.gpu.scorer import Scorer

    torch.manual_seed(0)
    table, head = torch.randn(7, 5), torch.nn.Linear(5, 7, bias=False)

    def body(input_ids, use_cache):
        if len(input_ids) > limit:
            raise torch.cuda.OutOfMemoryError("fake")
        return SimpleNamespace(last_hidden_state=table[input_ids])
    scorer = Scorer.__new__(Scorer)
    scorer.torch, scorer.device = torch, "cpu"
    scorer.qwen = SimpleNamespace(model=SimpleNamespace(model=body, lm_head=head))
    windows = [SimpleNamespace(token_ids=[(i + k * k) % 7 for k in range(6)], scored_start=1 + i % 3) for i in range(5)]
    return scorer, windows, lambda ids: head(table[ids])


def test_batched_losses_equal_one_window_at_a_time(monkeypatch):
    """Chỉ tính logits ở token được chấm, chia nhỏ theo LOGIT_ROWS, vẫn cho đúng NLL của cách tính thẳng từng cửa sổ."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr("src.gpu.scorer.LOGIT_ROWS", 4)
    scorer, windows, logits = _fake_scorer(torch)
    with torch.no_grad():
        got = scorer.losses(windows)
        for w, value in zip(windows, got, strict=True):
            ids = torch.tensor(w.token_ids)
            rows = torch.log_softmax(logits(ids).double(), dim=-1)
            direct = -sum(rows[k - 1, ids[k]].item() for k in range(w.scored_start, len(ids)))
            assert value == pytest.approx(direct, rel=1e-6)


def test_a_batch_that_does_not_fit_is_split_without_changing_the_score():
    """GPU hết bộ nhớ ở lô 5 cửa sổ: lô được chia đôi, và NLL từng cửa sổ giữ nguyên thứ tự."""
    torch = pytest.importorskip("torch")
    with torch.no_grad():
        results = [scorer.losses(windows) for scorer, windows, _ in (_fake_scorer(torch, limit) for limit in (5, 2, 1))]
        assert results[1] == pytest.approx(results[0], rel=1e-6) and results[2] == pytest.approx(results[0], rel=1e-6)
        scorer, windows, _ = _fake_scorer(torch, 0)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            scorer.losses(windows)


def test_a_part_stops_when_its_fp32_differs_from_the_saved_run():
    """Mốc FP32 lệch bản lưu, hoặc phủ tài liệu khác, thì lượt đo dừng trước khi chấm biến thể nào."""
    from src.gpu.scorer import check_reference

    def score(*values):
        return {"doc_stats": [{"doc_index": i, "nll": v} for i, v in enumerate(values)]}
    check_reference(score(7000.0, 50.0), score(7000.0001, 50.0))
    with pytest.raises(ValueError, match="differs"):
        check_reference(score(7000.0, 50.0), score(7000.0, 50.001))
    with pytest.raises(ValueError, match="other documents"):
        check_reference(score(7000.0), score(7000.0, 50.0))


def test_harm_ratio_is_left_empty_only_when_rounding_does_no_measurable_harm():
    """Tỉ số k_clip/k_round không có nghĩa khi CI của mẫu số chứa 0."""
    for r in _table("four_sources"):
        assert (r["ratio"] == "") == (r["round_low"] <= 0)


def test_speed_is_compared_with_bf16_inside_each_run():
    """Máy chủ chậm gấp đôi không làm đổi tỉ số so với BF16, và khoảng qua các lượt lấy đúng hai đầu."""
    def saved(server: float, int4: float) -> dict:
        """Một lượt giả: BF16 mất ``server`` giây, INT4 mất ``server * int4`` giây."""
        timing = [dict(model=m, round=k, prefill_seconds=server * f, decode_seconds=server * f) for k in range(3) for m, f in (("bf16", 1), ("int4", int4))]
        return dict(gpu="x", timing=timing, matmul=[])
    rows = repeat_rows([*speed_rows("a", saved(1.0, 0.9)), *speed_rows("b", saved(2.0, 0.9)), *speed_rows("c", saved(1.0, 1.5))])
    decode = next(r for r in rows if r["task"] == "decode" and r["model"] == "int4_group128_quant")
    assert (decode["runs"], decode["lowest_ratio"], decode["highest_ratio"]) == (3, pytest.approx(0.9), pytest.approx(1.5))


def test_every_prediction_has_a_verdict_and_the_bounds_are_the_published_ones():
    """Ngưỡng bác bỏ trong cấu hình đúng là ngưỡng in trong tệp dự đoán."""
    assert [r["experiment"] for r in _table("four_methods_verdicts")] == [f"M{i}" for i in range(1, 13)]
    text = (ROOT / "report/du_doan_bon_phuong_an.md").read_text(encoding="utf-8")
    c = CONFIG["four_methods_criteria"]
    printed = ["ΔNLL của MinMax dưới 3,", "[3; 20]", "không quá 0,002", "ít nhất 20%", "PPL không quá 0,02", "ΔNLL không quá 0,01"]
    assert all(p in text for p in printed)
    assert (c["m1_dnll"], c["m6_ratio"], c["m7_gap"], c["m8_gain"], c["m11_ppl"], c["m11_dnll"]) == (3.0, [3, 20], 0.002, 0.2, 0.02, 0.01)
