"""Bước cân bằng của SINQ128 có tốn thời gian tỉ lệ với số vòng K không?

Bậc O(K N) có hai biến; ``complexity`` chỉ quét N. Ở đây N giữ nguyên, K tăng gấp đôi từng bước. Mã xử lý mọi mảnh cùng lúc nên luôn
chạy đủ K vòng: mảnh nào dừng sớm thì chỉ giữ nguyên scale, không bớt việc.

Dùng bởi ``scripts/save_timing_run.py --controls``; ``run_all.py`` phát lại kết quả đã lưu.
Phụ trách: TV3.
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter

import numpy as np

from src.core.config import Config
from src.experiments.complexity import bootstrap_slope_ci, log_log_slope
from src.quant.tv3_sinq import SinqSettings, balance


def balance_cost(config: Config) -> dict[str, list[dict]]:
    """Từng lần đo theo K; và một dòng độ dốc log–log cùng đường thẳng ``giây = a + b K``."""
    analysis, settings = config["analysis"], SinqSettings(**config["quantization"]["sinq"])
    spec = analysis["balance_cost"]
    tiles = np.random.default_rng([config["seed"], 16]).normal(size=spec["tiles_shape"])
    balance(tiles, replace(settings, rounds=2))  # làm nóng
    runs = []
    for repeat in range(int(spec["repeats"])):  # xen kẽ các K để máy chậm dần thì mọi K cùng chịu
        for rounds in spec["rounds"]:
            start = perf_counter()
            balance(tiles, replace(settings, rounds=int(rounds)))
            seconds = perf_counter() - start
            runs.append(dict(rounds=int(rounds), repeat=repeat, weights=tiles.size, seconds=seconds, ns_per_weight=1e9 * seconds / tiles.size))
    times = {k: np.array([r["seconds"] for r in runs if r["rounds"] == k]) for k in map(int, spec["rounds"])}
    medians = [float(np.median(t)) for t in times.values()]
    slope, r2 = log_log_slope(list(times), medians)
    low, high = bootstrap_slope_ci(times, np.random.default_rng(analysis["bootstrap_seed"]), analysis["slope_bootstrap_samples"],
                                   (1 - analysis["confidence"]) / 2)
    per_round, fixed = np.polyfit(list(times), medians, 1)
    return {"balance_rounds": runs,
            "balance_slope": [dict(weights=tiles.size, points=len(times), slope=slope, r2=r2, ci_low=low, ci_high=high,
                                   ns_per_weight_per_round=1e9 * float(per_round) / tiles.size, ns_per_weight_fixed=1e9 * float(fixed) / tiles.size)]}
