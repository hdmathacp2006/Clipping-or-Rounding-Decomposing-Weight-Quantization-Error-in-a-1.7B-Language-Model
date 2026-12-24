"""Runtime and memory scaling benchmarks with log-log slope fits."""
from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from src.config import Config
from src.io import host_peak_rss_bytes, read_csv_rows, read_json, save_table, verify_inventory
from src.ops import NUMPY_OPS
from src.quantize import bfloat16_bits, quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.strategies import ThresholdRequest, build_all_strategies
from src.synthetic import SyntheticGenerator


# Timing CSVs quoted by the report, replayed from the saved run; results/tv3/*.csv holds the latest measurement.
TIMING_REPORT = "tv3/report_run"


def replay_timing(config: Config, results: Path) -> None:
    """Copy the SHA-256-checked timing run quoted by the report into ``results`` (large-N tables to ``tv3/large``)."""
    folder = config.path("snapshots") / config["analysis"]["timing_snapshot"]
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    for name in files:
        target = results / "tv3" / name if name.startswith("large/") else results / TIMING_REPORT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((folder / name).read_bytes())
    large = results / "tv3" / "large"
    # Runs saved before the beyond-L3 fit existed: derive it from the replayed repeats.
    if "large/beyond_l3_slopes.csv" not in files and "large/complexity_loglog.csv" in files:
        save_beyond_l3(large / "beyond_l3_slopes.csv", read_csv_rows(large / "complexity_loglog.csv"),
                       read_csv_rows(large / "cache_levels.csv"), config["analysis"])


def cache_steps(folder: Path) -> list[dict]:
    """Median ns/weight with the working set beyond L3 over the median inside L2, per method and phase."""
    cache = {(r["method"], r["phase"], r["level"]): float(r["crossing_n"]) for r in read_csv_rows(folder / "cache_levels.csv")
             if r["crossing_n"]}
    timing = read_csv_rows(folder / "complexity_summary.csv")
    rows = []
    for method, phase in dict.fromkeys((r["method"], r["phase"]) for r in timing):
        ns = [(int(r["size"]), float(r["ns_per_element"])) for r in timing if (r["method"], r["phase"]) == (method, phase)]
        inside = [v for n, v in ns if n < cache.get((method, phase, "L2"), 0)]
        beyond = [v for n, v in ns if n > cache.get((method, phase, "L3"), float("inf"))]
        if inside and beyond:
            low, high = float(np.median(inside)), float(np.median(beyond))
            rows.append(dict(method=method, phase=phase, ns_inside_l2=low, ns_beyond_l3=high, ratio=high / low))
    return rows


def _verdict_row(run: str, r: dict) -> dict:
    """One E11/E12 verdict; ``lowest``/``highest`` over its rounds: cold/warm difference (E11), fall of the decode
    share from T = 1 to T = 128 (E12)."""
    if r["experiment"] == "E11":
        rounds = [float(x) for x in re.findall(r"-?\d+\.\d+", r["measured"].split("(")[0])]
    else:
        few, many = (re.findall(r"\d+\.\d+", part) for part in r["measured"].split("T = 128:"))
        rounds = [round(float(a) - float(b), 3) for a, b in zip(few, many, strict=True)]
    return dict(run=run, experiment=r["experiment"], measured=r["measured"], verdict=r["verdict"],
                lowest=min(rounds, default=""), highest=max(rounds, default=""))


def replay_controls(config: Config, results: Path) -> list[dict]:
    """Replay the memory-copy control and decode cost, and list the E11/E12 verdict of every saved timing run."""
    target = results / TIMING_REPORT
    target.mkdir(parents=True, exist_ok=True)
    verdicts = []
    for key in ("controls_snapshot", "timing_reruns"):
        folder = config.path("snapshots") / config["analysis"][key]
        files = read_json(folder / "manifest.json")["files"]
        verify_inventory(folder, files)
        for name in files:
            if key == "controls_snapshot":
                path = target / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((folder / name).read_bytes())
            elif name.endswith("timing_verdicts.csv"):
                verdicts += [_verdict_row(f"{folder.name}/{name.split('-')[0]}", r) for r in read_csv_rows(folder / name)]
    saved = [_verdict_row(config["analysis"]["timing_snapshot"].split("/")[-1], r)
             for r in read_csv_rows(target / "timing_verdicts.csv")]
    large = results / "tv3" / "large"
    save_table(large / "cache_steps.csv", cache_steps(large))
    save_table(target / "timing_verdicts_all_runs.csv", saved + verdicts)
    return saved + verdicts


def log_log_slope(sizes: Sequence[int], times_s: Sequence[float]) -> tuple[float, float]:
    """Estimate empirical complexity exponent via ordinary least squares on log-log scale."""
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
    """CI of the log-log slope: resample the repeats of every size, refit on the bootstrap medians."""
    sizes = list(times)
    draws = [log_log_slope(sizes, [np.median(rng.choice(times[n], times[n].size)) for n in sizes])[0]
             for _ in range(samples)]
    low, high = np.quantile(draws, [alpha, 1 - alpha])
    return float(low), float(high)


def beyond_l3_slopes(loglog: list[dict], cache: list[dict], analysis: dict):
    """Runtime slope over the sizes strictly above each method's L3 crossing: points, R^2 and bootstrap CI."""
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
        if len(times) < 3:  # a slope through two points has no residual, R^2 = 1 says nothing
            continue
        times = {n: np.asarray(v) for n, v in sorted(times.items())}
        slope, r2 = log_log_slope(list(times), [np.median(v) for v in times.values()])
        low, high = bootstrap_slope_ci(times, rng, analysis["slope_bootstrap_samples"], alpha)
        yield dict(method=key[0], phase=key[1], l3_crossing_n=crossing, min_size=min(times), points=len(times),
                   slope=slope, r2=r2, ci_low=low, ci_high=high)


def save_beyond_l3(path: Path, loglog: list[dict], cache: list[dict], analysis: dict) -> None:
    """Write the beyond-L3 fits; nothing when the OS reported no L3 or too few sizes lie beyond it."""
    fits = list(beyond_l3_slopes(loglog, cache, analysis))
    if fits:
        save_table(path, fits)


def theoretical_bytes_per_weight(method: str, phase: str, group: int) -> float:
    """Peak bytes allocated per input weight, counted from the NumPy code before measuring.

    The float64 input already exists. Arrays alive at the peak (8 B per float64, 1 B per int8 code):
    - per-tensor ``select``: |x| (8). ``quantize`` (``quantize_tensor``): clipped 8, codes 1, restored 8,
      e_clip/e_round/e_total 24, one squared temporary 8, then |x| 8 + mask 1 for the clip count -> 50.
    - Group ``select``: padded copy 8 + |x| 8 (sym); padded copy 8 + per-group min/max work (asym).
    - SINQ ``select``: old and new balanced copy plus one temporary (24); then row spread, spread and scaled copy (24).
      ``quantize``: spread and scaled copy (16) stay alive under the asymmetric quantizer (57) -> 73, and the final
      sums reach the same 16 + 57 = 73.
    - Group ``quantize``: padded copy 8, codes 1, restored 8, three error arrays 24, squared temporary 8
      -> 49; asymmetric adds the clipped copy 8 -> 57. Per-group scale/threshold arrays add c/G.
    """
    per_group = {("minmax", "select"): (8, 0), ("sinq128", "select"): (24, 56),
                 ("group128_quant", "select"): (16, 8), ("group128_asym", "select"): (8, 40),
                 ("minmax", "quantize"): (50, 0), ("sinq128", "quantize"): (73, 72),
                 ("group128_quant", "quantize"): (49, 16), ("group128_asym", "quantize"): (57, 56)}
    base, extra = per_group[(method, phase)]
    return base + extra / group


def benchmark(job: tuple[str, str, int, dict[str, Any]]) -> list[dict[str, Any]]:
    """Measure runtime and peak RSS for one ``(method, phase, size)`` job; each method uses its own threshold."""
    method, phase, size, settings = job
    values = SyntheticGenerator.gaussian(settings["seed"], size)
    selector = build_all_strategies(settings["quantization"])[method]
    request = ThresholdRequest(values, settings["bits"], chunk_elements=settings["chunk"])
    # Per-tensor quantize is timed with the method's own threshold (MinMax: max|x|).
    threshold = selector.select(request) if phase == "quantize" and selector.granularity == "per_tensor" else 0.0
    rows: list[dict[str, Any]] = []
    def operation() -> None:
        if phase == "select":
            selector.select(request)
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


class ComplexityBenchmark:
    """Empirical runtime and memory scaling benchmark suite."""

    def __init__(self, config: Config) -> None:
        """Initialize benchmark parameters from ``config``."""
        self.config = config

    def run(self, sizes: Sequence[int] | None = None, folder=None) -> list[dict]:
        """Write scaling samples, medians and fitted slopes (default: ``analysis.complexity_sizes``)."""
        analysis = dict(self.config["analysis"])
        if sizes is not None:
            analysis["complexity_sizes"] = list(sizes)
        folder = folder or self.config.path("results") / "tv3"
        q = self.config["quantization"]
        settings = {
            "seed": self.config["seed"],
            "quantization": q,
            "bits": q["bits"][0],
            "chunk": q["chunk_elements"],
            "repeats": analysis["complexity_repeats"],
            "warmup": analysis["complexity_warmup"],
            "trace_allocations": True,
        }
        rng = np.random.default_rng(analysis["bootstrap_seed"])
        alpha = (1 - analysis["confidence"]) / 2
        summaries = []
        rows: list[dict[str, Any]] = []
        slopes: list[dict[str, Any]] = []
        for method in build_all_strategies(q):
            for phase in ("select", "quantize"):
                medians = []
                for size in analysis["complexity_sizes"]:
                    with ProcessPoolExecutor(max_workers=1) as pool:
                        samples = pool.submit(benchmark, (method, phase, size, settings)).result()
                    rows.extend(samples)
                    medians.append(
                        (
                            size,
                            float(np.median([r["seconds"] for r in samples])),
                            samples[-1]["peak_rss_bytes"],
                            samples[-1]["peak_traced_bytes"],
                        )
                    )
                    n, seconds, rss, traced = medians[-1]
                    summaries.append(dict(method=method, phase=phase, size=n,
                                          median_seconds=seconds, ns_per_element=1e9 * seconds / n,
                                          peak_rss_bytes=rss,
                                          baseline_rss_bytes=samples[-1]["baseline_rss_bytes"],
                                          peak_traced_bytes=traced,
                                          theory_bytes_per_weight=theoretical_bytes_per_weight(
                                              method, phase, q["group_size"])))
                times = {n: np.array([r["seconds"] for r in rows if (r["method"], r["phase"], r["size"]) == (method, phase, n)])
                         for n, *_ in medians}
                for minimum in (min(analysis["complexity_sizes"]), analysis["large_n_minimum"]):
                    subset = np.asarray([row for row in medians if row[0] >= minimum])
                    for index, metric in enumerate(("seconds", "peak_rss_bytes", "peak_traced_bytes"), start=1):
                        if np.any(subset[:, index] <= 0):
                            raise RuntimeError(f"Unavailable measurement: {metric}")
                        slope, r2 = log_log_slope(subset[:, 0], subset[:, index])
                        low = high = ""
                        if metric == "seconds":
                            low, high = bootstrap_slope_ci({n: times[n] for n in subset[:, 0].astype(int)}, rng,
                                                           analysis["slope_bootstrap_samples"], alpha)
                        slopes.append(
                            {
                                "method": method,
                                "phase": phase,
                                "metric": metric,
                                "minimum": minimum,
                                "slope": slope,
                                "r2": r2,
                                "ci_low": low,
                                "ci_high": high,
                            }
                        )
        save_table(folder / "complexity_loglog.csv", rows)
        save_table(folder / "complexity_slopes.csv", slopes)
        save_table(folder / "complexity_summary.csv", summaries)
        save_table(folder / "memory_constant.csv", list(memory_constants(summaries)))
        cache = list(cache_crossings(cache_sizes(), summaries))
        save_table(folder / "cache_levels.csv", cache)
        save_beyond_l3(folder / "beyond_l3_slopes.csv", rows, cache, analysis)
        return summaries

    def __repr__(self) -> str:
        """Return a concise representation of the benchmark runner."""
        return f"ComplexityBenchmark(seed={self.config['seed']})"


def dequant_payloads(size: int, group_size: int, seed: int) -> dict[str, tuple]:
    """Stored payload and restore-to-FP32 operation for each storage format of ``size`` weights."""
    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.01, 0.1, size // group_size).astype(np.float32)
    int4 = NUMPY_OPS.pack_int4(rng.integers(-7, 8, size, dtype=np.int8))
    int8 = rng.integers(-127, 128, size, dtype=np.int8)
    fp32 = rng.normal(size=size).astype(np.float32)
    fp16 = fp32.astype(np.float16)
    bf16 = bfloat16_bits(fp32)
    return {
        "int4_group": (int4.nbytes + scales.nbytes, lambda: (
            NUMPY_OPS.unpack_int4(int4, (size,)).reshape(-1, group_size).astype(np.float32) * scales[:, None])),
        "int8_group": (int8.nbytes + scales.nbytes, lambda: (
            int8.reshape(-1, group_size).astype(np.float32) * scales[:, None])),
        "float16": (fp16.nbytes, lambda: fp16.astype(np.float32)),
        "bfloat16": (bf16.nbytes, lambda: (bf16.astype(np.uint32) << 16).view(np.float32)),
    }


def dequant_benchmark(config: Config) -> tuple[list[dict], list[dict]]:
    """Time restoring each storage format to FP32 versus N, with throughput and log-log slopes."""
    analysis = config["analysis"]
    group_size = config["quantization"]["group_size"]
    rows: list[dict] = []
    for size in analysis["complexity_sizes"]:
        for name, (stored, operation) in dequant_payloads(size, group_size, config["seed"]).items():
            times = []
            for _ in range(analysis["complexity_repeats"]):
                start = perf_counter()
                operation()
                times.append(perf_counter() - start)
            seconds = float(np.median(times))
            rows.append(dict(format=name, size=size, stored_bytes=stored, median_seconds=seconds,
                             ns_per_element=1e9 * seconds / size,
                             bytes_per_second=(stored + 4 * size) / seconds))
    slopes = []
    for name in dict.fromkeys(row["format"] for row in rows):
        subset = [row for row in rows if row["format"] == name]
        for minimum in (min(analysis["complexity_sizes"]), analysis["large_n_minimum"]):
            chosen = [row for row in subset if row["size"] >= minimum]
            slope, r2 = log_log_slope([r["size"] for r in chosen], [r["median_seconds"] for r in chosen])
            slopes.append(dict(format=name, minimum=minimum, slope=slope, r2=r2))
    folder = config.path("results") / "tv3"
    save_table(folder / "dequant_cost.csv", rows)
    save_table(folder / "dequant_slopes.csv", slopes)
    return rows, slopes



def memory_constants(summaries: list[dict]):
    """Measured bytes per weight = slope of tracemalloc peak between the two largest N, next to theory."""
    for method, phase in dict.fromkeys((r["method"], r["phase"]) for r in summaries):
        rows = sorted((r for r in summaries if (r["method"], r["phase"]) == (method, phase)), key=lambda r: r["size"])
        (n1, b1), (n2, b2) = ((r["size"], r["peak_traced_bytes"]) for r in rows[-2:])
        measured = (b2 - b1) / (n2 - n1)
        theory = rows[-1]["theory_bytes_per_weight"]
        yield dict(method=method, phase=phase, theory_bytes_per_weight=theory, measured_bytes_per_weight=measured,
                   relative_gap=(measured - theory) / theory)


def copy_job(job: tuple[int, int, int, int]) -> list[dict]:
    """Time writing ``arrays`` copies of an N-vector: freshly allocated, and into arrays touched beforehand.

    Both are one pass of memory traffic with no arithmetic, so their log-log slope against N shows what
    the allocator and RAM alone add to an O(N) algorithm.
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
        if repeat:  # the first pass only warms up
            rows += [dict(kind="fresh", size=size, repeat=repeat, seconds=middle - start),
                     dict(kind="preallocated", size=size, repeat=repeat, seconds=end - middle)]
    return rows


def copy_control(config: Config) -> dict[str, list[dict]]:
    """Memory-only control for the beyond-L3 slopes: same bytes per weight as ``quantize``, no arithmetic."""
    from concurrent.futures import ProcessPoolExecutor

    analysis = config["analysis"]
    arrays = int(analysis["copy_arrays"])
    sizes = [n for n in analysis["complexity_sizes"] + analysis["complexity_sizes_large"] if n >= analysis["copy_minimum"]]
    runs = []
    for size in sizes:  # one process per size, one at a time, as in the main benchmark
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


def decode_cost(config: Config) -> list[dict]:
    """INT4 payload -> FP32 for the Group128, Group128Asym and SINQ128 formats, timed in alternation."""
    size, group = int(config["analysis"]["decode_size"]), config["quantization"]["group_size"]
    rng = np.random.default_rng(config["seed"])
    scales = rng.uniform(0.01, 0.1, size // group).astype(np.float32)
    signed = NUMPY_OPS.pack_int4(rng.integers(-7, 8, size, dtype=np.int8))
    zeros = rng.integers(0, 16, size // group, dtype=np.uint8)
    width = int(config["analysis"]["decode_columns"])  # SINQ128 adds one FP32 scale per column of the matrix
    columns = rng.uniform(1, 2, width).astype(np.float32)
    operations = {
        "group128_quant": (signed.nbytes + scales.nbytes, lambda: (
            NUMPY_OPS.unpack_int4(signed, (size,)).reshape(-1, group).astype(np.float32) * scales[:, None])),
        "group128_asym": (signed.nbytes + scales.nbytes + zeros.nbytes, lambda: (
            (NUMPY_OPS.unpack_int4(signed, (size,)).reshape(-1, group).astype(np.float32)
             - zeros.astype(np.float32)[:, None]) * scales[:, None])),
        "sinq128": (signed.nbytes + scales.nbytes + zeros.nbytes + columns.nbytes, lambda: (
            ((NUMPY_OPS.unpack_int4(signed, (size,)).reshape(-1, group).astype(np.float32)
              - zeros.astype(np.float32)[:, None]) * scales[:, None]).reshape(-1, width) * columns))}
    times = {name: [] for name in operations}
    for repeat in range(int(config["analysis"]["decode_repeats"]) + 1):
        for name, (_, operation) in operations.items():
            start = perf_counter()
            operation()
            if repeat:
                times[name].append(perf_counter() - start)
    base = np.array(times["group128_quant"])
    boot = np.random.default_rng(config["analysis"]["bootstrap_seed"]).integers(
        base.size, size=(config["analysis"]["bootstrap_samples"], base.size))
    rows = []
    for name, (stored, _) in operations.items():
        t = np.array(times[name])
        ratios = np.median(t[boot], axis=1) / np.median(base[boot], axis=1)  # same repeat drawn for both formats
        rows.append(dict(method=name, size=size, bits_per_weight=8 * stored / size, repeats=t.size,
                         median_seconds=float(np.median(t)), time_over_symmetric=float(np.median(t) / np.median(base)),
                         ratio_low=float(np.quantile(ratios, 0.025)), ratio_high=float(np.quantile(ratios, 0.975))))
    return rows


def cache_sizes() -> dict[str, int]:
    """L2/L3 cache bytes reported by the OS (Windows CIM or Linux sysfs); empty if unavailable."""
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
    """N at which the working set (input 8 B + c bytes per weight) outgrows each cache level; blank if unknown."""
    for method, phase in dict.fromkeys((r["method"], r["phase"]) for r in summaries):
        c = next(r["theory_bytes_per_weight"] for r in summaries if (r["method"], r["phase"]) == (method, phase))
        for level in ("L2", "L3"):
            size = sizes.get(level)
            yield dict(method=method, phase=phase, level=level, cache_bytes=size,
                       working_bytes_per_weight=8 + c, crossing_n=size / (8 + c) if size else None)


def matmul_payloads(out_features: int, in_features: int, group_size: int, seed: int,
                    weight_scale: float, block_elements: int) -> dict[str, tuple]:
    """Stored weight of one projection per format and the operation turning it into ``W @ X``."""
    rng = np.random.default_rng(seed)
    size = out_features * in_features
    weight = (rng.standard_normal(size) * weight_scale).astype(np.float32)
    scales = (np.abs(weight).reshape(-1, group_size).max(axis=1) / 7).astype(np.float32)
    int4 = NUMPY_OPS.pack_int4(np.clip(np.rint(weight.reshape(-1, group_size) / scales[:, None]), -7, 7).astype(np.int8))
    scales8 = (np.abs(weight).reshape(-1, group_size).max(axis=1) / 127).astype(np.float32)
    int8 = np.rint(weight.reshape(-1, group_size) / scales8[:, None]).astype(np.int8)
    fp16 = weight.astype(np.float16)
    bf16 = bfloat16_bits(weight)
    shape = (out_features, in_features)
    rows_per_block = max(1, block_elements // in_features)

    def int4_blockwise(x: np.ndarray) -> np.ndarray:
        out = np.empty((out_features, x.shape[1]), dtype=np.float32)
        per_row = in_features // group_size
        for start in range(0, out_features, rows_per_block):
            stop = min(start + rows_per_block, out_features)
            codes = NUMPY_OPS.unpack_int4(int4[start * in_features // 2: stop * in_features // 2],
                                          ((stop - start) * in_features,))
            block = (codes.reshape(-1, group_size).astype(np.float32)
                     * scales[start * per_row: stop * per_row, None]).reshape(stop - start, in_features)
            out[start:stop] = block @ x
        return out

    return {
        "float32": (weight.nbytes, lambda x: weight.reshape(shape) @ x),
        "float16_native": (fp16.nbytes, lambda x: fp16.reshape(shape) @ x.astype(np.float16)),
        "float16": (fp16.nbytes, lambda x: fp16.astype(np.float32).reshape(shape) @ x),
        "bfloat16": (bf16.nbytes, lambda x: (bf16.astype(np.uint32) << 16).view(np.float32).reshape(shape) @ x),
        "int8_group": (int8.nbytes + scales8.nbytes,
                       lambda x: (int8.astype(np.float32) * scales8[:, None]).reshape(shape) @ x),
        "int4_group": (int4.nbytes + scales.nbytes, lambda x: (
            NUMPY_OPS.unpack_int4(int4, (size,)).reshape(-1, group_size).astype(np.float32) * scales[:, None]
        ).reshape(shape) @ x),
        "int4_group_blockwise": (int4.nbytes + scales.nbytes, int4_blockwise),
    }


def matmul_benchmark(config: Config) -> list[dict]:
    """CPU cost of one projection ``W @ X`` per storage format (decode inside the timed region)."""
    analysis = config["analysis"]
    group_size = config["quantization"]["group_size"]
    rows = []
    for out_features, in_features in analysis["matmul_shapes"]:
        x = np.random.default_rng(analysis["matmul_x_seed"]).standard_normal(
            (in_features, analysis["matmul_tokens"])).astype(np.float32)
        payloads = matmul_payloads(out_features, in_features, group_size, config["seed"],
                                   analysis["matmul_weight_scale"], analysis["matmul_block_elements"])
        reference = payloads["float32"][1](x)
        for name, (stored, operation) in payloads.items():
            operation(x)  # warmup
            times = []
            for _ in range(analysis["complexity_repeats"]):
                start = perf_counter()
                result = operation(x)
                times.append(perf_counter() - start)
            error = float(np.linalg.norm(result.astype(np.float64) - reference) / np.linalg.norm(reference))
            rows.append(dict(format=name, out_features=out_features, in_features=in_features,
                             tokens=analysis["matmul_tokens"], stored_bytes=stored,
                             median_seconds=float(np.median(times)), relative_output_error=error))
    for row in rows:
        base = next(r for r in rows if (r["format"], r["out_features"], r["in_features"]) ==
                    ("float32", row["out_features"], row["in_features"]))
        row["time_over_float32"] = row["median_seconds"] / base["median_seconds"]
    save_table(config.path("results") / "tv3" / "matmul_cost.csv", rows)
    return rows
