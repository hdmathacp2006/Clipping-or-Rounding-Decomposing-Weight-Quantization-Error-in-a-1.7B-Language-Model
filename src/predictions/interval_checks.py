"""CI của từng phép so có phủ đủ 95% không, và có thiếu nguồn dao động nào không?

Bốn phép kiểm thêm ngày 27/12/2026, sau khi đã biết kết quả; chúng kiểm phương pháp dựng CI, không phải dự đoán. (1) Độ phủ của CI theo
tài liệu cho từng cặp ở bảng so sánh của báo cáo. (2) Các tài liệu đứng cạnh nhau có phụ thuộc nhau không. (3) CI bốc lại cả lưới lẫn
tài liệu phủ bao nhiêu, và CI Student cộng hai phương sai phủ bao nhiêu. (4) Tỉ số k_clip/k_round khi tính thêm dao động do lưới.
Đầu vào: NLL từng tài liệu ở ``data/saved_runs`` (``analysis.coverage_snapshot``, ``four_methods_runs``), ``results/a3/four_grid_noise.csv``.
Đầu ra: ``results/tv3/coverage_pairs.csv``, ``document_order.csv``; ``results/a3/two_sources.csv``, ``source_ratio_grids.csv``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only interval_checks``
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.io import read_csv_rows, save_tables
from src.core.uncertainty import (PairedDocuments, order_dependence, plasmode_hits, source_errors, t_quantile, two_source_coverage,
                                  two_source_interval, wilson)
from src.gpu.four_methods import key
from src.predictions.four_methods import GROUPED, METHODS, grid_parts, load_folder, merged_scores

REFERENCE = "fp32_reference"


def document_checks(scores: dict[str, dict], checks: dict, analysis: dict) -> tuple[list[dict], list[dict]]:
    """Độ phủ của CI theo tài liệu, và phép kiểm thứ tự tài liệu, cho từng cặp ở ``checks["pairs"]``."""
    paired, rng = PairedDocuments(scores, analysis), np.random.default_rng(analysis["bootstrap_seed"])
    cover, order = [], []
    trials, samples, confidence = analysis["coverage_trials"], analysis["coverage_bootstrap_samples"], analysis["confidence"]
    for first, second in checks["pairs"]:
        difference = paired.nll(first) - paired.nll(second)
        for documents in analysis["coverage_sizes"]:
            hits, _ = plasmode_hits(difference, paired.tokens, documents, 1, trials, samples, confidence, rng)
            low, high = wilson(hits, trials, confidence)
            cover.append(dict(first=first, second=second, documents=documents, trials=trials, draws=samples, coverage=hits / trials,
                              wilson_low=low, wilson_high=high, truth=float(difference.sum() / paired.tokens.sum())))
        lag, p_value, blocks = order_dependence(difference, paired.tokens, checks["block_lengths"], checks["permutations"], analysis, rng)
        order += [dict(first=first, second=second, lag1=lag, p_value=p_value, block=length, ci_low=low, ci_high=high, width_ratio=ratio)
                  for length, (low, high, ratio) in blocks.items()]
    return cover, order


def grid_scores(config: Config, merged: dict[str, dict]) -> dict[int, dict[str, np.ndarray]]:
    """Số bit → phương án → NLL (lưới lặp, tài liệu) ở P100; FP32 là một mảng lặp lại cho đủ số lưới. MinMax không có: nó lặp ở ngưỡng khác."""
    runs, found = config["four_methods_runs"], {}
    for bits, saved in ((4, load_folder(config.path("snapshots") / runs["grids_int4"])), (8, None)):
        found[bits] = {}
        for method, part in grid_parts(merged, bits, dict.fromkeys(GROUPED, 1.0), saved).items():
            paired = PairedDocuments(part["evaluation"], config["analysis"])
            found[bits][method] = np.array([paired.nll(n) for n in part["evaluation"] if n not in (REFERENCE, "base")])
            found[bits][REFERENCE] = np.repeat(paired.nll(REFERENCE)[None], len(found[bits][method]), axis=0)
    return found


def two_source_rows(scores: dict[int, dict[str, np.ndarray]], tokens: np.ndarray, checks: dict, analysis: dict) -> list[dict]:
    """Hiệu trung bình qua các lưới, sai số chuẩn của từng nguồn, hai loại CI và độ phủ của chúng."""
    rows, trials, confidence = [], analysis["coverage_trials"], analysis["confidence"]
    for names in checks["pairs"]:
        bits = int(names[0][-1])
        first, second = (name.removesuffix(f"_int{bits}") for name in names)
        if not {first, second} <= set(scores[bits]):
            continue
        difference, rng = scores[bits][first] - scores[bits][second], np.random.default_rng(analysis["bootstrap_seed"])
        count, size = difference.shape
        draws = [(rng.integers(count, size=count), rng.integers(size, size=size)) for _ in range(analysis["bootstrap_samples"])]
        low, high = two_source_interval(difference, tokens, *(np.array(d) for d in zip(*draws)), confidence)
        mean, by_grid, by_document = source_errors(difference, tokens)
        half = t_quantile((1 + confidence) / 2, count - 1) * float(np.hypot(by_grid, by_document))
        hits, wide_hits = two_source_coverage(difference, tokens, analysis, rng)
        (one, two), (three, four) = wilson(hits, trials, confidence), wilson(wide_hits, trials, confidence)
        rows.append(dict(bits=bits, first=first, second=second, grids=count, mean=mean, se_grid=by_grid, se_document=by_document,
                         both_low=low, both_high=high, wide_low=mean - half, wide_high=mean + half, trials=trials, both_coverage=hits / trials,
                         both_wilson_low=one, both_wilson_high=two, wide_coverage=wide_hits / trials, wide_wilson_low=three, wide_wilson_high=four))
    return rows


def ratio_rows(merged: dict[str, dict], noise: list[dict], analysis: dict) -> list[dict]:
    """k_clip/k_round ở P99,75 khi ΔNLL của rounding dao động thêm theo lưới: độ lệch chuẩn đo ở ``four_grid_noise``, nhân biến Student.

    Nếu CI của ΔNLL_round chứa 0 thì tỉ số không xác định và để trống.
    """
    paired, rows = PairedDocuments(merged, analysis), []
    spread = {(r["method"], int(r["bits"])): r for r in noise}
    for bits in (4, 8):
        for method in METHODS:
            grid, rng = spread[method, bits], np.random.default_rng(analysis["bootstrap_seed"])
            (clip, clip_boot), (rnd, rnd_boot) = (paired.gap(key(method, bits, kind, 0.9975)) for kind in ("clip_only", "round_only"))
            scale = merged[key(method, bits, "round_only", 0.9975)]["mse"] / merged[key(method, bits, "clip_only", 0.9975)]["mse"]
            moved = rnd_boot + float(grid["sd"]) * rng.standard_t(int(grid["grids"]) - 1, rnd_boot.size)
            low, high = paired.ci(moved)
            ratio = [float(clip / rnd * scale), *paired.ci(clip_boot / moved * scale)] if low > 0 else ["", "", ""]
            rows.append(dict(method=method, bits=bits, percentile=0.9975, grid_sd=float(grid["sd"]), dnll_round=float(rnd), round_low=low,
                             round_high=high, ratio=ratio[0], ratio_low=ratio[1], ratio_high=ratio[2]))
    return rows


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi bốn bảng kiểm CI."""
    analysis, checks, results = config["analysis"], config["interval_checks"], config.path("results")
    folder = config.path("snapshots") / analysis["coverage_snapshot"]
    cover, order = document_checks(load_folder(folder)["matrix"]["evaluation"], checks, analysis)
    merged = merged_scores(config)
    two = two_source_rows(grid_scores(config, merged), PairedDocuments(merged, analysis).tokens, checks, analysis)
    save_tables(results / "tv3", dict(coverage_pairs=cover, document_order=order))
    save_tables(results / "a3", dict(two_sources=two, source_ratio_grids=ratio_rows(merged, read_csv_rows(results / "a3/four_grid_noise.csv"), analysis)))
    return {}
