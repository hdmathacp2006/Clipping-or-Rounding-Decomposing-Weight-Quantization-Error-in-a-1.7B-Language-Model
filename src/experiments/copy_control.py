"""Đối chứng: chỉ chép bộ nhớ, không tính toán, thì thời gian có tăng nhanh hơn N không?

Dùng bởi ``scripts/save_timing_run.py --controls``; ``run_all.py`` phát lại kết quả đã lưu.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np

from src.core.config import Config
from src.experiments.complexity import bootstrap_slope_ci, log_log_slope


def copy_job(job: tuple[int, int, int, int]) -> list[dict]:
    """Thời gian ghi ``arrays`` bản sao của một vectơ N phần tử: vào mảng mới cấp, và vào mảng đã chạm trước.

    Cả hai chỉ là một lượt đi qua bộ nhớ, nên độ dốc log–log của chúng cho biết riêng việc cấp phát và RAM cộng thêm bao nhiêu vào một
    thuật toán O(N).
    """
    size, arrays, repeats, seed = job
    x = np.random.default_rng([seed, size]).normal(size=size)
    ready = [np.ones(size) for _ in range(arrays)]
    rows = []
    for repeat in range(repeats + 1):
        start = perf_counter()
        fresh = [x.copy() for _ in range(arrays)]
        middle = perf_counter()
        for target in ready:
            np.copyto(target, x)
        end = perf_counter()
        del fresh
        if repeat:  # lượt đầu chỉ làm nóng
            rows += [dict(kind="fresh", size=size, repeat=repeat, seconds=middle - start),
                     dict(kind="preallocated", size=size, repeat=repeat, seconds=end - middle)]
    return rows


def copy_control(config: Config) -> dict[str, list[dict]]:
    """Đối chứng cho độ dốc sau L3: cùng số byte mỗi trọng số như ``quantize``, không có phép tính nào."""
    from concurrent.futures import ProcessPoolExecutor

    analysis = config["analysis"]
    arrays = int(analysis["copy_arrays"])
    sizes = [n for n in analysis["complexity_sizes"] + analysis["complexity_sizes_large"] if n >= analysis["copy_minimum"]]
    runs = []
    for size in sizes:  # mỗi N một tiến trình, lần lượt, như phép đo chính
        with ProcessPoolExecutor(max_workers=1) as pool:
            runs += pool.submit(copy_job, (size, arrays, analysis["complexity_repeats"], config["seed"])).result()
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    slopes = []
    for kind in ("fresh", "preallocated"):
        times = {n: np.array([r["seconds"] for r in runs if (r["kind"], r["size"]) == (kind, n)]) for n in sizes}
        medians = {n: float(np.median(t)) for n, t in times.items()}
        slope, r2 = log_log_slope(sizes, list(medians.values()))
        low, high = bootstrap_slope_ci(times, rng, analysis["slope_bootstrap_samples"], (1 - analysis["confidence"]) / 2)
        slopes.append(dict(kind=kind, arrays=arrays, min_size=min(sizes), max_size=max(sizes), points=len(sizes),
                           slope=slope, r2=r2, ci_low=low, ci_high=high,
                           gib_per_second_small=8 * arrays * sizes[0] / medians[sizes[0]] / 2**30,
                           gib_per_second_large=8 * arrays * sizes[-1] / medians[sizes[-1]] / 2**30))
    return {"copy_runs": runs, "copy_slopes": slopes}
