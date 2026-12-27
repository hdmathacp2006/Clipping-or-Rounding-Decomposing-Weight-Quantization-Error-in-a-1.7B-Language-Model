"""Bốn phương án ở cùng bộ ngưỡng, cùng phép tách nguồn, cùng số lưới; và mỗi định dạng chạy thật nhanh đến đâu? Chấm M1–M12.

Đầu vào: ``data/saved_runs/{four_methods,formats}`` và các lượt trước ghi ở ``four_methods_runs`` (mã GPU ở ``src/gpu``),
``report/du_doan_bon_phuong_an.md``. Mọi lượt dùng cùng 62 tài liệu, nên ghép cặp được theo tài liệu.
Đầu ra: ``results/a3/four_*.csv``, ``format_*.csv``, ``four_methods_verdicts.csv``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only gpu_four_methods``
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.config import Config
from src.core.io import read_json, save_tables, verify_inventory
from src.core.uncertainty import PairedDocuments
from src.gpu.four_methods import key, read_key
from src.predictions.format_timing import quality_rows, repeat_rows, speed_rows
from src.predictions.four_methods_verdicts import score_four_methods
from src.predictions.limits import grid_tables

METHODS = ("minmax", "group128_quant", "group128_asym", "sinq128")
GROUPED = METHODS[1:]
GRID_PAIRS = (("sinq128", "group128_asym"), ("group128_asym", "group128_quant"), ("sinq128", "group128_quant"),
              *((m, "minmax") for m in GROUPED))


def load_folder(folder: Path) -> dict[str, dict]:
    """Mọi tệp của một lượt đã lưu, sau khi kiểm SHA-256."""
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    return {name.removesuffix(".json"): read_json(folder / name) for name in files}


def _earlier_name(run: str, name: str) -> str | None:
    """Tên biến thể ở một lượt trước → tên thống nhất; ``None`` nếu biến thể không thuộc bảng này."""
    if name == "fp32_reference":
        return None
    if run == "matrix":
        method, _, bits = name.rpartition("_int")
        return key(method, int(bits), "full", 1.0) if method in METHODS else None
    if run in ("curve", "shuffle"):  # Group128 INT4: p99.5_full
        head, _, kind = name.partition("_")
        return key("group128_quant", 4, "full", float(head[1:]) / 100) if kind == "full" else None
    if run == "confirm":  # sinq128@99.95, INT4
        method, _, percentile = name.partition("@")
        return key(method, 4, "full", float(percentile) / 100)
    label, _, rest = name.partition("_p9975_int")  # decompose: sinq128_p9975_int4_clip_only
    method = {"group128": "group128_quant", "sinq128": "sinq128"}.get(label)
    return key(method, int(rest[0]), rest[2:], 0.9975) if method and rest else None


def merged_scores(config: Config) -> dict[str, dict]:
    """Mọi lượt chấm trên 62 tài liệu dưới một bảng tên; báo lỗi nếu hai lượt bất đồng về FP32. Lượt mới thắng khi trùng tên."""
    snapshots, runs = config.path("snapshots"), config["four_methods_runs"]
    merged: dict[str, dict] = {}
    for run, place in runs["earlier"].items():
        path = snapshots / place
        saved = load_folder(path.parent)[path.name]
        scores = saved.get("evaluation") or saved["result"]
        _same_reference(merged, scores)
        for name, score in scores.items():
            new = _earlier_name(run, name)
            if new:
                merged[new] = dict(score, mse=score["mse"] if "mse" in score else saved["sweep"][name]["mse_total"])
    for part in load_folder(snapshots / runs["four_methods"]).values():
        _same_reference(merged, part["evaluation"])
        merged.update({name: score for name, score in part["evaluation"].items() if name != "fp32_reference"})
    return merged


def _same_reference(merged: dict[str, dict], scores: dict[str, dict]) -> None:
    """Nhận mốc FP32 đầu tiên; các mốc sau phải trùng tới 1e-6 trên từng tài liệu."""
    nll = lambda score: [d["nll"] for d in score["doc_stats"]]
    if not np.allclose(nll(merged.setdefault("fp32_reference", scores["fp32_reference"])), nll(scores["fp32_reference"]), rtol=1e-6):
        raise ValueError("Two runs disagree on the FP32 reference")


def threshold_table(merged: dict[str, dict], paired: PairedDocuments) -> list[dict]:
    """ΔNLL của mọi phương án ở mọi ngưỡng đã đo, và hiệu so với P100 của chính phương án đó."""
    rows = []
    for name in (n for n in merged if n != "fp32_reference" and read_key(n)["kind"] == "full"):
        job = read_key(name)
        (point, boot), base = paired.gap(name), key(job["method"], job["bits"], "full", 1.0)
        gap, gap_boot = paired.gap(name, base)
        (low, high), (gap_low, gap_high) = paired.ci(boot), paired.ci(gap_boot)
        rows.append(dict(method=job["method"], bits=job["bits"], percentile=job["percentile"], ppl=merged[name]["ppl"], mse=merged[name]["mse"],
                         dnll=float(point), dnll_low=low, dnll_high=high, gap=float(gap), gap_low=gap_low, gap_high=gap_high))
    rows.sort(key=lambda r: (r["bits"], METHODS.index(r["method"]), r["percentile"]))
    for bits, method in dict.fromkeys((r["bits"], r["method"]) for r in rows):
        group = [r for r in rows if (r["bits"], r["method"]) == (bits, method)]
        best, smallest = min(group, key=lambda r: r["dnll"]), min(group, key=lambda r: r["mse"])
        for r in group:
            r.update(best_model=int(r is best), best_mse=int(r is smallest))
    return rows


def source_table(merged: dict[str, dict], paired: PairedDocuments) -> list[dict]:
    """Tác hại của riêng cắt và riêng làm tròn ở P99,75, và tỉ số k_clip/k_round, cho cả bốn phương án ở hai mức bit."""
    rows = []
    for bits in (4, 8):
        for method in METHODS:
            names = {kind: key(method, bits, kind, 0.9975) for kind in ("clip_only", "round_only", "full")}
            (clip, clip_boot), (rnd, rnd_boot), (full, full_boot) = (paired.gap(names[k]) for k in ("clip_only", "round_only", "full"))
            m_clip, m_round = (merged[names[k]]["mse"] for k in ("clip_only", "round_only"))
            ends = {k: paired.ci(b) for k, b in (("clip", clip_boot), ("round", rnd_boot), ("full", full_boot))}
            # Tỉ số chỉ có nghĩa khi tác hại của làm tròn khác 0: CI của mẫu số chứa 0 thì để trống.
            ratio, ratio_low, ratio_high = "", "", ""
            if ends["round"][0] > 0:
                ratio = (float(clip) / m_clip) / (float(rnd) / m_round)
                ratio_low, ratio_high = paired.ci((clip_boot / m_clip) / (rnd_boot / m_round))
            rows.append(dict(method=method, bits=bits, percentile=0.9975, mse_clip=m_clip, mse_round=m_round, dnll_clip=float(clip),
                             dnll_round=float(rnd), dnll_full=float(full), k_clip=float(clip) / m_clip, k_round=float(rnd) / m_round,
                             ratio=ratio, ratio_low=ratio_low, ratio_high=ratio_high,
                             **{f"{k}_{side}": v[i] for k, v in ends.items() for i, side in enumerate(("low", "high"))}))
    return rows


def grid_parts(merged: dict[str, dict], bits: int, percentiles: dict[str, float], saved: dict[str, dict] | None = None) -> dict[str, dict]:
    """Điểm của lưới gốc (``base``) và các lưới lặp, theo phương án; ``saved`` là các lượt lưới đã có từ trước. Phương án chưa có lưới thì vắng."""
    parts = {}
    for method, percentile in percentiles.items():
        if saved and method in saved:
            parts[method] = saved[method]
            continue
        grids = {read_key(n)["kind"]: s for n, s in merged.items() if n != "fp32_reference" and "/grid_" in n
                 and read_key(n)["method"] == method and read_key(n)["bits"] == bits}
        if not grids:
            continue
        parts[method] = dict(evaluation={"fp32_reference": merged["fp32_reference"], "base": merged[key(method, bits, "full", percentile)], **grids})
    return parts


def grid_study(merged: dict[str, dict], bits: int, percentiles: dict[str, float], analysis: dict,
               saved: dict[str, dict] | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """Ba bảng của ``grid_tables`` ở một mức bit. Phương án chưa có đủ lưới thì không có dòng nào, và mọi cặp chứa nó cũng vậy."""
    parts = grid_parts(merged, bits, percentiles, saved)
    return tuple([dict(bits=bits, **r) for r in table] for table in grid_tables(parts, analysis, tuple(p for p in GRID_PAIRS if set(p) <= set(parts))))


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi mọi bảng và phán quyết M1–M12; trả các dòng cho ``ket_qua.csv``."""
    analysis, runs, snapshots = config["analysis"], config["four_methods_runs"], config.path("snapshots")
    merged = merged_scores(config)
    paired = PairedDocuments(merged, analysis)
    low_bits = grid_study(merged, 4, {"minmax": 0.9895, **dict.fromkeys(GROUPED, 1.0)}, analysis, load_folder(snapshots / runs["grids_int4"]))
    high_bits = grid_study(merged, 8, dict.fromkeys(METHODS, 1.0), analysis)
    grids, noise, pairs = (a + b for a, b in zip(low_bits, high_bits))
    timed = {place: next(iter(load_folder(snapshots / place).values())) for place in runs["timing"]}
    speed = [row for place, saved in timed.items() for row in speed_rows(place, saved)]
    tables = dict(four_thresholds=threshold_table(merged, paired), four_sources=source_table(merged, paired), four_grids=grids,
                  four_grid_noise=noise, four_grid_pairs=pairs, format_speed=speed, format_repeats=repeat_rows(speed),
                  format_quality=quality_rows(timed[runs["formats"]], analysis))
    tables["four_methods_verdicts"] = score_four_methods(config["four_methods_criteria"], tables)
    save_tables(config.path("results") / "a3", tables)
    return {name: tables[name] for name in ("four_thresholds", "four_sources", "four_grids", "format_quality", "format_repeats")}
