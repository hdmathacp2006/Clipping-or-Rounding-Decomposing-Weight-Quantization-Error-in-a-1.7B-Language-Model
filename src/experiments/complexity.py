"""Thời gian và bộ nhớ của bốn phương án tăng theo số trọng số N với bậc nào?

Đầu vào: trọng số Gauss có seed, cỡ ở ``analysis.complexity_sizes``.
Đầu ra: ``results/tv3/complexity*.csv``, ``memory_constant.csv``, ``cache_levels.csv``, ``beyond_l3_slopes.csv`` và hai hình.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only complexity``
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from src.core.config import Config
from src.core.io import host_peak_rss_bytes, save_table, save_tables
from src.core.synthetic import SyntheticGenerator
from src.quant.ops_numpy import NUMPY_OPS
from src.quant.quantize import abs_quantile, quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.quant.strategies import build_all_strategies
from src.quant.strategy import ThresholdRequest


def log_log_slope(sizes: Sequence[int], times_s: Sequence[float]) -> tuple[float, float]:
    """Độ dốc và R² của hồi quy log(giá trị) theo log(N); độ dốc 1 nghĩa là O(N)."""
    lx = np.log(np.asarray(sizes, dtype=np.float64))
    ly = np.log(np.maximum(np.asarray(times_s, dtype=np.float64), 1e-12))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return float(slope), float(r2)


def bootstrap_slope_ci(times: dict[int, np.ndarray], rng: np.random.Generator, samples: int,
                       alpha: float) -> tuple[float, float]:
    """CI của độ dốc: bốc lại các lần lặp ở mỗi N rồi hồi quy trên trung vị."""
    sizes = list(times)
    draws = [log_log_slope(sizes, [np.median(rng.choice(times[n], times[n].size)) for n in sizes])[0]
             for _ in range(samples)]
    low, high = np.quantile(draws, [alpha, 1 - alpha])
    return float(low), float(high)


def beyond_l3_slopes(loglog: list[dict], cache: list[dict], analysis: dict):
    """Độ dốc thời gian chỉ trên các N mà dữ liệu đã vượt cache L3 của từng phương án."""
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    alpha = (1 - analysis["confidence"]) / 2
    for level in cache:
        if level["level"] != "L3" or not level["crossing_n"]:
            continue
        key = (level["method"], level["phase"])
        crossing = float(level["crossing_n"])
        times: dict[int, list[float]] = {}
        for r in loglog:
            if (r["method"], r["phase"]) == key and int(r["size"]) > crossing:
                times.setdefault(int(r["size"]), []).append(float(r["seconds"]))
        if len(times) < 3:  # đường qua hai điểm luôn có R² = 1, không nói lên gì
            continue
        times = {n: np.asarray(v) for n, v in sorted(times.items())}
        slope, r2 = log_log_slope(list(times), [np.median(v) for v in times.values()])
        low, high = bootstrap_slope_ci(times, rng, analysis["slope_bootstrap_samples"], alpha)
        yield dict(method=key[0], phase=key[1], l3_crossing_n=crossing, min_size=min(times), points=len(times),
                   slope=slope, r2=r2, ci_low=low, ci_high=high)


def save_beyond_l3(path: Path, loglog: list[dict], cache: list[dict], analysis: dict) -> None:
    """Ghi các độ dốc trên; bỏ qua nếu máy không báo cỡ L3 hoặc quá ít N vượt L3."""
    fits = list(beyond_l3_slopes(loglog, cache, analysis))
    if fits:
        save_table(path, fits)


def theoretical_bytes_per_weight(method: str, phase: str, group: int) -> float:
    """Số byte cấp phát lúc đỉnh cho mỗi trọng số, đếm từ mã NumPy trước khi đo.

    Đầu vào FP64 có sẵn không tính. Mảng còn sống lúc đỉnh (8 B mỗi FP64, 1 B mỗi mã int8):
    - per-tensor ``select``: |x| 8. ``quantize``: bản cắt 8, mã 1, khôi phục 8, ba mảng sai số 24, bình phương tạm 8 -> 49; cộng 1 của mặt nạ
      đếm phần tử bị cắt -> 50.
    - nhóm ``select``: bản đệm 8 + |x| 8 (đối xứng), hoặc bản đệm 8 + min/max từng nhóm (bất đối xứng).
    - SINQ ``select``: bản cân bằng cũ, mới và một mảng tạm (24). ``quantize``: scale trải ra và bản đã chia (16) sống cùng bộ lượng tử
      bất đối xứng (57) -> 73.
    - nhóm ``quantize``: bản đệm 8, mã 1, khôi phục 8, ba mảng sai số 24, bình phương tạm 8 -> 49; bất đối xứng thêm bản cắt 8 -> 57.
      Scale và ngưỡng của nhóm thêm c/G.
    """
    per_group = {("minmax", "select"): (8, 0), ("sinq128", "select"): (24, 56),
                 ("group128_quant", "select"): (16, 8), ("group128_asym", "select"): (8, 40),
                 ("minmax", "quantize"): (50, 0), ("sinq128", "quantize"): (73, 72),
                 ("group128_quant", "quantize"): (49, 16), ("group128_asym", "quantize"): (57, 56)}
    base, extra = per_group[(method, phase)]
    return base + extra / group


def select_percentile(method: str, values: np.ndarray, group: int, percentile: float) -> Any:
    """Ngưỡng khi ``percentile < 1``, đúng phép chọn mà ``quantize`` dùng: cả ma trận với MinMax, từng nhóm với hai phương án theo nhóm."""
    if method == "minmax":
        return abs_quantile(values, percentile)
    groups = np.pad(values.ravel(), (0, -values.size % group)).reshape(-1, group)
    if method == "group128_quant":
        return np.quantile(np.abs(groups), percentile, axis=1)
    return NUMPY_OPS._asym_range(groups, values.size, percentile)


def benchmark(job: tuple[str, str, int, dict[str, Any]]) -> list[dict[str, Any]]:
    """Thời gian từng lần lặp và đỉnh RAM của một ``(phương án, pha, N)``; mỗi phương án dùng ngưỡng của chính nó."""
    method, phase, size, settings = job
    values = SyntheticGenerator.gaussian(settings["seed"], size)
    selector = build_all_strategies(settings["quantization"])[method]
    request = ThresholdRequest(values, settings["bits"], chunk_elements=settings["chunk"])
    # Lượng tử per-tensor bấm giờ với ngưỡng của chính phương án (MinMax: max|x|).
    threshold = selector.select(request) if phase == "quantize" and selector.granularity == "per_tensor" else 0.0
    rows: list[dict[str, Any]] = []
    def operation() -> None:
        """Việc được bấm giờ."""
        if phase == "select":
            selector.select(request)
        elif phase == "select_percentile":
            select_percentile(method, values, selector.group_size if method != "minmax" else 0, settings["percentile"])
        elif method == "group128_quant":
            quantize_groupwise_numpy(values, settings["bits"], selector.group_size)
        elif method == "group128_asym":
            quantize_groupwise_asym(values, settings["bits"], selector.group_size, ops=NUMPY_OPS)
        elif method == "sinq128":
            selector.quantize(request)
        else:
            quantize_tensor(values, settings["bits"], threshold)
    for _ in range(settings.get("warmup", 0)):
        operation()
    baseline = host_peak_rss_bytes()
    for repeat in range(settings["repeats"]):
        start = perf_counter()
        operation()
        elapsed = perf_counter() - start
        rows.append(
            {
                "method": method,
                "phase": phase,
                "size": size,
                "repeat": repeat,
                "seconds": elapsed,
                "peak_rss_bytes": host_peak_rss_bytes(),
                "baseline_rss_bytes": baseline,
            }
        )
    if settings.get("trace_allocations"):
        import tracemalloc

        tracemalloc.start()
        try:
            operation()
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        for row in rows:
            row["peak_traced_bytes"] = peak
    return rows


def summarize(samples: list[dict], group_size: int) -> dict[str, Any]:
    """Một dòng ``complexity_summary.csv`` từ các lần lặp của một ``(phương án, pha, N)``: trung vị giây, RAM, c."""
    last = samples[-1]
    method, phase, n = last["method"], last["phase"], last["size"]
    seconds = float(np.median([r["seconds"] for r in samples]))
    return dict(method=method, phase=phase, size=n, median_seconds=seconds, ns_per_element=1e9 * seconds / n,
                peak_rss_bytes=last["peak_rss_bytes"], baseline_rss_bytes=last["baseline_rss_bytes"],
                peak_traced_bytes=last["peak_traced_bytes"],
                theory_bytes_per_weight=theoretical_bytes_per_weight(method, phase, group_size))


def fit_slopes(samples: list[dict], summary: list[dict], analysis: dict, rng: np.random.Generator) -> list[dict]:
    """Độ dốc log–log của thời gian và bộ nhớ cho một ``(phương án, pha)``, trên toàn dải N và riêng dải N lớn.

    Chỉ thời gian có CI: bộ nhớ gần như không đổi giữa các lần lặp.
    """
    alpha, rows = (1 - analysis["confidence"]) / 2, []
    times = {s["size"]: np.array([r["seconds"] for r in samples if r["size"] == s["size"]]) for s in summary}
    for minimum in (min(analysis["complexity_sizes"]), analysis["large_n_minimum"]):
        chosen = [s for s in summary if s["size"] >= minimum]
        sizes = [s["size"] for s in chosen]
        for metric, column in (("seconds", "median_seconds"), ("peak_rss_bytes",) * 2, ("peak_traced_bytes",) * 2):
            values = [s[column] for s in chosen]
            if min(values) <= 0:
                raise RuntimeError(f"Unavailable measurement: {metric}")
            slope, r2 = log_log_slope(sizes, values)
            low = high = ""
            if metric == "seconds":
                low, high = bootstrap_slope_ci({n: times[n] for n in sizes}, rng, analysis["slope_bootstrap_samples"], alpha)
            rows.append(dict(method=chosen[0]["method"], phase=chosen[0]["phase"], metric=metric, minimum=minimum,
                             slope=slope, r2=r2, ci_low=low, ci_high=high))
    return rows


class ComplexityBenchmark:
    """Đo thời gian và bộ nhớ của bốn phương án theo số trọng số N, ở hai pha chọn tham số và lượng tử."""

    def __init__(self, config: Config) -> None:
        """Giữ cấu hình; mọi kích cỡ, số lần lặp và seed lấy từ phần ``analysis``."""
        self.config = config

    def measure(self, method: str, phase: str, analysis: dict) -> list[dict[str, Any]]:
        """Các lần lặp của một ``(phương án, pha)``; mỗi N chạy trong một tiến trình riêng để đỉnh RAM không lẫn."""
        quant = self.config["quantization"]
        settings = {"seed": self.config["seed"], "quantization": quant, "bits": quant["bits"][0],
                    "chunk": quant["chunk_elements"], "repeats": analysis["complexity_repeats"],
                    "warmup": analysis["complexity_warmup"], "trace_allocations": True, "percentile": analysis["selection_percentile"]}
        rows: list[dict[str, Any]] = []
        for size in analysis["complexity_sizes"]:
            with ProcessPoolExecutor(max_workers=1) as pool:
                rows += pool.submit(benchmark, (method, phase, size, settings)).result()
        return rows

    def run(self, sizes: Sequence[int] | None = None, folder: Path | None = None) -> list[dict]:
        """Ghi số đo từng lần, trung vị, độ dốc và mốc cache vào ``folder``; mặc định ``analysis.complexity_sizes``."""
        analysis = dict(self.config["analysis"])
        if sizes is not None:
            analysis["complexity_sizes"] = list(sizes)
        folder = folder or self.config.path("results") / "tv3"
        quant = self.config["quantization"]
        rng = np.random.default_rng(analysis["bootstrap_seed"])
        rows, summaries, slopes = [], [], []
        for method in build_all_strategies(quant):
            for phase in ("select", "quantize"):
                samples = self.measure(method, phase, analysis)
                summary = [summarize([r for r in samples if r["size"] == n], quant["group_size"])
                           for n in analysis["complexity_sizes"]]
                rows += samples
                summaries += summary
                slopes += fit_slopes(samples, summary, analysis, rng)
        cache = list(cache_crossings(cache_sizes(), summaries))
        save_tables(folder, {"complexity_loglog": rows, "complexity_slopes": slopes, "complexity_summary": summaries,
                             "memory_constant": list(memory_constants(summaries)), "cache_levels": cache})
        save_beyond_l3(folder / "beyond_l3_slopes.csv", rows, cache, analysis)
        return summaries

    def __repr__(self) -> str:
        """Tên lớp và seed."""
        return f"ComplexityBenchmark(seed={self.config['seed']})"


def repeat_phases(config: Config, passes: int, phases: Sequence[str] = ("quantize",)) -> list[dict[str, Any]]:
    """Đo lại các ``phases`` ở mọi N từ ``repeat_minimum``, ``passes`` lượt. SINQ128 chọn percentile sau khi cân bằng, như Group128Asym,
    nên không đo riêng ``select_percentile`` của nó.

    Mỗi lượt đi hết bốn phương án rồi mới sang lượt sau, nên một lúc máy bận không rơi vào cùng một điểm ở mọi lượt.
    """
    analysis = dict(config["analysis"])
    analysis["complexity_sizes"] = [n for n in analysis["complexity_sizes"] + analysis["complexity_sizes_large"] if n >= analysis["repeat_minimum"]]
    bench = ComplexityBenchmark(config)
    return [dict(run=k, method=r["method"], phase=r["phase"], size=r["size"], repeat=r["repeat"], seconds=r["seconds"])
            for k in range(1, passes + 1) for phase in phases for method in build_all_strategies(config["quantization"])
            if (phase, method) != ("select_percentile", "sinq128") for r in bench.measure(method, phase, analysis)]


def memory_constants(summaries: list[dict]):
    """Số byte mỗi trọng số đo bằng độ dốc giữa hai N lớn nhất, đặt cạnh giá trị lý thuyết."""
    for method, phase in dict.fromkeys((r["method"], r["phase"]) for r in summaries):
        rows = sorted((r for r in summaries if (r["method"], r["phase"]) == (method, phase)), key=lambda r: r["size"])
        (n1, b1), (n2, b2) = ((r["size"], r["peak_traced_bytes"]) for r in rows[-2:])
        measured = (b2 - b1) / (n2 - n1)
        theory = rows[-1]["theory_bytes_per_weight"]
        yield dict(method=method, phase=phase, theory_bytes_per_weight=theory, measured_bytes_per_weight=measured,
                   relative_gap=(measured - theory) / theory)


def cache_sizes() -> dict[str, int]:
    """Cỡ cache L2, L3 do hệ điều hành báo (Windows CIM hoặc Linux sysfs); rỗng nếu không có."""
    import platform
    import subprocess

    sizes: dict[str, int] = {}
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Select-Object -First 1 | "
                                  "ForEach-Object { \"$($_.L2CacheSize) $($_.L3CacheSize)\" })"],
                                 capture_output=True, text=True, timeout=60).stdout.split()
            sizes = {"L2": int(out[0]) * 1024, "L3": int(out[1]) * 1024}
        else:
            for index in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
                level = (index / "level").read_text().strip()
                if level in ("2", "3"):
                    text = (index / "size").read_text().strip().upper()
                    sizes[f"L{level}"] = int(text.rstrip("K")) * 1024 if text.endswith("K") else int(text)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}
    return {level: size for level, size in sizes.items() if size > 0}


def cache_crossings(sizes: dict[str, int], summaries: list[dict]):
    """N mà tại đó dữ liệu làm việc (đầu vào 8 B cộng c byte mỗi trọng số) lớn hơn từng mức cache."""
    for method, phase in dict.fromkeys((r["method"], r["phase"]) for r in summaries):
        c = next(r["theory_bytes_per_weight"] for r in summaries if (r["method"], r["phase"]) == (method, phase))
        for level in ("L2", "L3"):
            size = sizes.get(level)
            yield dict(method=method, phase=phase, level=level, cache_bytes=size,
                       working_bytes_per_weight=8 + c, crossing_n=size / (8 + c) if size else None)


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/tv3/complexity*.csv``, hằng số bộ nhớ, mốc cache và hai hình; trả bảng trung vị."""
    from src.experiments.complexity_plots import plot_loglog, plot_ns_per_weight

    summaries = ComplexityBenchmark(config).run()
    folder = config.path("results") / "tv3"
    plot_loglog(folder)
    plot_ns_per_weight(folder)
    return {"summary": summaries}
