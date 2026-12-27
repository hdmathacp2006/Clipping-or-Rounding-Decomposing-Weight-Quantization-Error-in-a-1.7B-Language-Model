"""Phát lại các lượt đo thời gian đã lưu (có kiểm SHA-256) mà báo cáo trích số."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.core.config import Config
from src.core.io import read_csv_rows, read_json, save_table, verify_inventory
from src.experiments.complexity import log_log_slope, save_beyond_l3


# Các CSV thời gian mà báo cáo trích, phát lại từ lượt đã lưu; results/tv3/*.csv là số đo mới nhất.
TIMING_REPORT = "tv3/report_run"


def replay_timing(config: Config, results: Path) -> None:
    """Chép lượt đo thời gian của báo cáo vào ``results/tv3/report_run``; bảng N lớn vào ``tv3/large``."""
    folder = config.path("snapshots") / config["analysis"]["timing_snapshot"]
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    for name in files:
        target = results / "tv3" / name if name.startswith("large/") else results / TIMING_REPORT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((folder / name).read_bytes())
    large = results / "tv3" / "large"
    # Lượt lưu trước khi có phép hồi quy sau L3: tính nó từ các lần lặp đã lưu.
    if "large/beyond_l3_slopes.csv" not in files and "large/complexity_loglog.csv" in files:
        save_beyond_l3(large / "beyond_l3_slopes.csv", read_csv_rows(large / "complexity_loglog.csv"),
                       read_csv_rows(large / "cache_levels.csv"), config["analysis"])


def cache_steps(folder: Path) -> list[dict]:
    """Nano giây mỗi trọng số khi dữ liệu vượt L3 chia cho khi còn nằm trong L2, theo phương án và pha."""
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


def doubling(summary: list[dict]) -> list[dict]:
    """Thời gian mỗi weight ở hai N lớn nhất (N sau gấp đôi N trước) và số lần thời gian tăng; O(N) thì tăng 2 lần."""
    rows = []
    for method, phase in dict.fromkeys((r["method"], r["phase"]) for r in summary):
        half, whole = sorted((r for r in summary if (r["method"], r["phase"]) == (method, phase)), key=lambda r: int(r["size"]))[-2:]
        rows.append(dict(method=method, phase=phase, half_size=int(half["size"]), size=int(whole["size"]), ns_half=float(half["ns_per_element"]),
                         ns_whole=float(whole["ns_per_element"]), growth=float(whole["median_seconds"]) / float(half["median_seconds"])))
    return rows


def replay_server(config: Config, results: Path) -> None:
    """Chép lượt đo trên máy chủ vào ``tv3/server`` và tính mức tăng thời gian khi N gấp đôi."""
    folder, target = config.path("snapshots") / config["analysis"]["server_snapshot"], results / "tv3/server"
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    for name in files:
        path = target / Path(name).name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((folder / name).read_bytes())
    save_table(target / "doubling.csv", doubling(read_csv_rows(target / "complexity_summary.csv")))


def replay_repeats(config: Config, results: Path) -> None:
    """Chép các lượt đo lặp vào ``tv3/repeats``; tính độ dốc của từng lượt và thời gian so với Group128Asym cùng lượt."""
    folder, target = config.path("snapshots") / config["analysis"]["repeat_snapshot"], results / "tv3/repeats"
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    target.mkdir(parents=True, exist_ok=True)
    for name in files:
        (target / name).write_bytes((folder / name).read_bytes())
    save_table(target / "repeat_summary.csv", repeat_summary(read_csv_rows(target / "repeat_runs.csv")))


def repeat_summary(rows: list[dict]) -> list[dict]:
    """Mỗi (lượt, phương án): độ dốc log–log của trung vị, ns/weight ở điểm N = 2^20, và tỉ số thời gian so với Group128Asym ở các N chung."""
    times: dict[tuple, list[float]] = {}
    for r in rows:
        times.setdefault((int(r["run"]), r["method"], int(r["size"])), []).append(float(r["seconds"]))
    ns = {key: 1e9 * float(np.median(v)) / key[2] for key, v in times.items()}
    out = []
    for run, method in dict.fromkeys((k[0], k[1]) for k in ns):
        sizes = sorted(k[2] for k in ns if k[:2] == (run, method))
        slope, r2 = log_log_slope(sizes, [ns[run, method, n] * n for n in sizes])
        ratio = float(np.median([ns[run, method, n] / ns[run, "group128_asym", n] for n in sizes if (run, "group128_asym", n) in ns]))
        out.append(dict(run=run, method=method, points=len(sizes), slope=slope, r2=r2, ns_at_1m=ns.get((run, method, 2 ** 20), ""),
                        ns_median=float(np.median([ns[run, method, n] for n in sizes])), time_over_asym=ratio))
    return out


def _verdict_row(run: str, r: dict) -> dict:
    """Một phán quyết E11 hoặc E12 của một lượt đã lưu.

    ``lowest``/``highest`` lấy trên các vòng đo: chênh lệch cache nguội/nóng (E11), mức giảm của phần giải mã từ T = 1 tới T = 128 (E12).
    """
    if r["experiment"] == "E11":
        rounds = [float(x) for x in re.findall(r"-?\d+\.\d+", r["measured"].split("(")[0])]
    else:
        few, many = (re.findall(r"\d+\.\d+", part) for part in r["measured"].split("T = 128:"))
        rounds = [round(float(a) - float(b), 3) for a, b in zip(few, many, strict=True)]
    return dict(run=run, experiment=r["experiment"], measured=r["measured"], verdict=r["verdict"],
                lowest=min(rounds, default=""), highest=max(rounds, default=""))


def replay_controls(config: Config, results: Path) -> list[dict]:
    """Phát lại đối chứng chép bộ nhớ và chi phí giải mã, và liệt kê phán quyết E11, E12 của mọi lượt đã lưu."""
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
