"""Vì sao độ dốc thời gian lệch khỏi 1, và chọn percentile có đúng O(N) không?

Đầu vào: các lượt đo đã lưu mà ``timing_replay`` chép vào ``results/tv3``.
Đầu ra: ``results/tv3/repeats/selection_summary.csv``, ``results/tv3/copy_model.csv``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only timing``
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.config import Config
from src.core.io import read_csv_rows, read_json, save_table, verify_inventory
from src.experiments.complexity import log_log_slope
from src.experiments.timing_replay import repeat_summary


def median_ns(rows: list[dict], per: int = 1) -> dict[int, float]:
    """Nano giây mỗi phần tử theo N: trung vị trong từng lượt rồi trung vị qua các lượt; ``per`` là số mảng của một lần đo."""
    times: dict[int, dict[str, list[float]]] = {}
    for r in rows:
        times.setdefault(int(r["size"]), {}).setdefault(r.get("run", ""), []).append(float(r["seconds"]))
    return {n: 1e9 * float(np.median([np.median(t) for t in runs.values()])) / (n * per) for n, runs in sorted(times.items())}


def selection_summary(rows: list[dict], cache: list[dict]) -> list[dict]:
    """Độ dốc của từng lượt đo lại phase chọn tham số, chỉ trên các N đã vượt L3 như bảng chính."""
    crossing = {r["method"]: float(r["crossing_n"]) for r in cache if (r["phase"], r["level"]) == ("select", "L3")}
    beyond = [r for r in rows if int(r["size"]) > crossing[r["method"]]]
    return [dict(phase=phase, **s) for phase in dict.fromkeys(r["phase"] for r in beyond)
            for s in repeat_summary([r for r in beyond if r["phase"] == phase])]


def copy_model(ns: dict[int, float], copy: dict[int, float], fit: int) -> dict:
    """Khớp ``ns(N) = a + k c(N)`` trên ``fit`` kích thước nhỏ nhất rồi dự đoán các kích thước còn lại.

    ``c(N)`` là thời gian chép một phần tử sang mảng mới, đo riêng. Mốc so sánh là giả thiết của ``T = C N``: ns mỗi trọng số không đổi,
    bằng trung bình của chính các điểm đã khớp. Sai số là độ lệch tương đối lớn nhất trên các kích thước không dùng để khớp.
    """
    sizes = sorted(ns)
    y, c = (np.array([d[n] for n in sizes]) for d in (ns, copy))
    k, a = np.polyfit(c[:fit], y[:fit], 1)
    worst = lambda predicted: float(np.max(np.abs(predicted / y[fit:] - 1)))
    return dict(slope=log_log_slope(sizes, y * sizes)[0], fixed_ns=float(a), copies=float(k), fitted=fit, held_out=len(sizes) - fit,
                model_error=worst(a + k * c[fit:]), constant_error=worst(np.full(len(sizes) - fit, y[:fit].mean())))


def copy_models(folder: Path, arrays: int, fit: int) -> list[dict]:
    """``copy_model`` của phase quantization trên laptop (ba lượt lặp) và trên máy chủ, mỗi máy dùng phép chép đo trên chính nó."""
    sources = {"laptop": (read_csv_rows(folder / "repeats/repeat_runs.csv"), "report_run"),
               "server": (read_csv_rows(folder / "server/complexity_loglog.csv"), "server")}
    rows = []
    for machine, (timing, where) in sources.items():
        copy = median_ns([r for r in read_csv_rows(folder / where / "copy_runs.csv") if r["kind"] == "fresh"], arrays)
        for method in dict.fromkeys(r["method"] for r in timing):
            chosen = [r for r in timing if (r["method"], r["phase"]) == (method, "quantize") and int(r["size"]) in copy]
            rows.append(dict(machine=machine, method=method, **copy_model(median_ns(chosen), copy, fit)))
    return rows


def run_timing_models(config: Config, results: Path) -> None:
    """Chép lượt đo phase chọn tham số vào ``tv3/repeats`` (có kiểm SHA-256) rồi ghi hai bảng trên."""
    analysis, target = config["analysis"], results / "tv3"
    folder = config.path("snapshots") / analysis["selection_snapshot"]
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    (target / "repeats/selection_runs.csv").write_bytes((folder / "selection_runs.csv").read_bytes())
    save_table(target / "repeats/selection_summary.csv",
               selection_summary(read_csv_rows(folder / "selection_runs.csv"), read_csv_rows(target / "large/cache_levels.csv")))
    save_table(target / "copy_model.csv", copy_models(target, int(analysis["copy_arrays"]), int(analysis["copy_model_fit_sizes"])))
