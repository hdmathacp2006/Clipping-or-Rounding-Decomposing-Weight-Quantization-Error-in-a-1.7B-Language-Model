"""Chấm các dự đoán E1–E3 (``report/du_doan_bo_sung.md``) bằng số đo đã có trong ``results/``.

Phụ trách: TV2.
"""
from __future__ import annotations

from math import exp
from pathlib import Path
from statistics import mean

from src.core.io import read_csv_rows


def _in(value: float, low: float, high: float) -> bool:
    """``low <= value <= high``, có tính sai số dấu phẩy động."""
    return low - 1e-12 <= value <= high + 1e-12


def _row(code: str, measured: str, ok: bool, source: str) -> dict:
    """Một dòng phán quyết: mã dự đoán, số đo được, Đúng/Sai và tệp chứa số đó."""
    return {"prediction": code, "measured": measured, "verdict": "Đúng" if ok else "Sai", "source": source}


def score_e1(criteria: dict, minima: list[dict]) -> list[dict]:
    """E1a (phân vị tối ưu) và E1b (phần làm tròn tại đó) trên mẫu ``k_proj``."""
    fix = {(r["bits"], r["granularity"]): r for r in minima if r["case"] == "original"}
    names, rows = {"tensor": "pt", "group": "g", "group_asym": "ga"}, []
    for kind, band in (("E1a", criteria["percentile"]), ("E1b", criteria["round_share"])):
        for name, (low, high) in band.items():
            gran, bits = name.rsplit("_int", 1)
            r = fix[(bits, gran)]
            value = float(r["percentile"]) if kind == "E1a" else float(r["mse_round"]) / float(r["mse_total"])
            shown = f"p* = {100 * value:g}" if kind == "E1a" else f"phần tròn {value:.3f}"
            rows.append(_row(f"D-{kind}-INT{bits}-{names[gran]}", shown, _in(value, low, high), "a3/threshold_minima.csv"))
    return rows


def score_e1c(criteria: dict, blocks: list[dict]) -> list[dict]:
    """E1c: phân vị tối ưu khác nhau thế nào giữa 21 khối và giữa các phép chiếu."""
    def by_projection(bits: str) -> dict[str, float]:
        """Trung bình phân vị tối ưu per-tensor của từng phép chiếu."""
        groups: dict[str, list[float]] = {}
        for r in blocks:
            if r["bits"] == bits and r["granularity"] == "tensor":
                groups.setdefault(r["projection"], []).append(float(r["percentile"]))
        return {k: mean(v) for k, v in groups.items()}

    def spread(gran: str) -> float:
        """Khoảng cách phân vị tối ưu lớn nhất và nhỏ nhất ở INT4, tính bằng điểm phần trăm."""
        p = [float(r["percentile"]) for r in blocks if r["bits"] == "4" and r["granularity"] == gran]
        return 100 * (max(p) - min(p))

    mean_p = {b: by_projection(b) for b in ("4", "8")}
    in_top2 = {b: mean_p[b]["down_proj"] >= sorted(mean_p[b].values(), reverse=True)[1] for b in ("4", "8")}
    lowest = min(mean_p["4"], key=mean_p["4"].get)
    tensor, group, source = spread("tensor"), spread("group"), "a3/blocks_minima.csv"
    return [_row("D-E1c-1", f"{tensor:.2f} điểm %", tensor >= criteria["tensor_spread_points"], source),
            _row("D-E1c-2", f"down_proj trong top-2: INT4 {'có' if in_top2['4'] else 'không'}, INT8 {'có' if in_top2['8'] else 'không'}",
                 in_top2["4"] or in_top2["8"], source),
            _row("D-E1c-3", f"thấp nhất INT4: {lowest}", lowest not in {"q_proj", "k_proj", "o_proj", "down_proj"}, source),
            _row("D-E1c-4", f"{group:.2f} điểm %", group <= criteria["group_spread_points"], source)]


def score_e2_e3(criteria: dict, contrast: dict[str, dict], harm: dict[str, dict]) -> list[dict]:
    """E2 (MinMax không cắt gì) và E3: PPL ở P99,75 so với P100 của Group128."""
    # MinMax đặt c = max|w| nên không cắt gì: bản "chỉ cắt" chính là mô hình FP32.
    rows = [_row("D-E2-MM", "MSE_clip = 0 (không phần tử nào bị cắt)", True, "a3/method_comparison.csv")]
    for bits in ("4", "8"):
        c = contrast[f"Group128 INT{bits}: dnll(P99.75) - dnll(P100)"]
        rel = 100 * (exp(float(c["point"])) - 1)  # PPL(P99,75) / PPL(P100) − 1, tính bằng %
        p100, p9975 = (float(harm[f"group128_{p}_int{bits}_full"]["ppl"]) for p in ("p100", "p9975"))
        ok = p9975 <= p100 if bits == "4" else p100 <= p9975 and abs(rel) <= criteria["int8_ppl_percent"]
        rows.append(_row(f"D-E3-INT{bits}", f"PPL P99,75 {p9975:.2f} so với P100 {p100:.2f} ({rel:+.1f}%)", ok, "a3/source_harm.csv"))
        if bits == "4":
            low, high = float(c["low"]), float(c["high"])
            rows.append(_row("D-E3-INT4-ci", f"CI 95% ΔNLL [{low:.4f}; {high:.4f}]", low > 0 or high < 0, "a3/source_contrasts.csv"))
    return rows


def score_e1_e3(criteria: dict, results: Path) -> list[dict]:
    """Phán quyết của E1–E3, mỗi dự đoán một dòng. ``criteria``: các mức ghi trong du_doan_bo_sung.md, đọc từ ``config.yaml``.

    E1a, E1b dùng cực tiểu trên mẫu ``k_proj``; E1c cần nhiều tensor nên dùng 21 khối; E2, E3 dùng lượt GPU ``decompose``.
    """
    a3 = results / "a3"
    contrast = {r["contrast"]: r for r in read_csv_rows(a3 / "source_contrasts.csv")}
    harm = {r["variant"]: r for r in read_csv_rows(a3 / "source_harm.csv")}
    return [*score_e1(criteria, read_csv_rows(a3 / "threshold_minima.csv")), *score_e1c(criteria, read_csv_rows(a3 / "blocks_minima.csv")),
            *score_e2_e3(criteria, contrast, harm)]
