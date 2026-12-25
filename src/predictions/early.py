"""Chấm các dự đoán E1–E3 (``report/du_doan_bo_sung.md``) bằng số đo đã có trong ``results/``."""
from __future__ import annotations

from math import exp
from pathlib import Path
from statistics import mean

from src.core.config import Config
from src.core.history import frozen_verdicts
from src.core.io import read_csv_rows


def _in(value: float, low: float, high: float) -> bool:
    """``low <= value <= high``, có tính sai số dấu phẩy động."""
    return low - 1e-12 <= value <= high + 1e-12


def _row(code: str, measured: str, ok: bool, source: str) -> dict:
    """Một dòng phán quyết: mã dự đoán, số đo được, Đúng/Sai và tệp chứa số đó."""
    return {"prediction": code, "measured": measured, "verdict": "Đúng" if ok else "Sai", "source": source}


# Khoảng ghi trong du_doan_bo_sung.md, theo (bit, kiểu chia nhóm): phân vị tối ưu và phần làm tròn trong MSE.
P_BAND = {("4", "tensor"): (0.990, 0.999), ("8", "tensor"): (0.9995, 0.99999),
          ("4", "group"): (0.992, 0.999), ("8", "group"): (0.999, 1.0),
          ("4", "group_asym"): (0.993, 1.0), ("8", "group_asym"): (0.999, 1.0)}
SHARE_BAND = {("4", "tensor"): (0.55, 0.85), ("8", "tensor"): (0.70, 0.97),
              ("4", "group"): (0.80, 1.0), ("8", "group"): (0.98, 1.0),
              ("4", "group_asym"): (0.80, 1.0), ("8", "group_asym"): (0.95, 1.0)}


def score_e1(minima: list[dict]) -> list[dict]:
    """E1a (phân vị tối ưu) và E1b (phần làm tròn tại đó) trên mẫu ``k_proj``."""
    fix = {(r["bits"], r["granularity"]): r for r in minima if r["case"] == "original"}
    names, rows = {"tensor": "pt", "group": "g", "group_asym": "ga"}, []
    for kind, band in (("E1a", P_BAND), ("E1b", SHARE_BAND)):
        for (bits, gran), (low, high) in band.items():
            r = fix[(bits, gran)]
            value = float(r["percentile"]) if kind == "E1a" else float(r["mse_round"]) / float(r["mse_total"])
            shown = f"p* = {100 * value:g}" if kind == "E1a" else f"phần tròn {value:.3f}"
            rows.append(_row(f"D-{kind}-INT{bits}-{names[gran]}", shown, _in(value, low, high), "a3/threshold_minima.csv"))
    return rows


def score_e1c(blocks: list[dict]) -> list[dict]:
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
    return [_row("D-E1c-1", f"{tensor:.2f} điểm %", tensor >= 0.2, source),
            _row("D-E1c-2", f"down_proj trong top-2: INT4 {'có' if in_top2['4'] else 'không'}, INT8 {'có' if in_top2['8'] else 'không'}",
                 in_top2["4"] or in_top2["8"], source),
            _row("D-E1c-3", f"thấp nhất INT4: {lowest}", lowest not in {"q_proj", "k_proj", "o_proj", "down_proj"}, source),
            _row("D-E1c-4", f"{group:.2f} điểm %", group <= 0.5, source)]


def score_e2_e3(config: Config, contrast: dict[str, dict], harm: dict[str, dict]) -> list[dict]:
    """E2 (hai tỉ số lấy từ phán quyết đã đóng băng) và E3: PPL ở P99,75 so với P100 của Group128."""
    # Hai tỉ số E2 cần một phương án đã bỏ khỏi đồ án, nên phán quyết lấy từ data/lich_su.
    rows = [_row(old["experiment"], old["measured"], old["verdict"] == "correct", "data/lich_su/phan_quyet_cu.csv")
            for old in frozen_verdicts(config, ("D-E2-INT4", "D-E2-INT8"))]
    # MinMax đặt c = max|w| nên không cắt gì: bản "chỉ cắt" chính là mô hình FP32.
    rows.append(_row("D-E2-MM", "MSE_clip = 0 (không phần tử nào bị cắt)", True, "a3/method_comparison.csv"))
    for bits in ("4", "8"):
        c = contrast[f"Group128 INT{bits}: dnll(P99.75) - dnll(P100)"]
        rel = 100 * (exp(float(c["point"])) - 1)  # PPL(P99,75) / PPL(P100) − 1, tính bằng %
        p100, p9975 = (float(harm[f"group128_{p}_int{bits}_full"]["ppl"]) for p in ("p100", "p9975"))
        ok = p9975 <= p100 if bits == "4" else p100 <= p9975 and abs(rel) <= 0.1
        rows.append(_row(f"D-E3-INT{bits}", f"PPL P99,75 {p9975:.2f} so với P100 {p100:.2f} ({rel:+.1f}%)", ok, "a3/source_harm.csv"))
        if bits == "4":
            low, high = float(c["low"]), float(c["high"])
            rows.append(_row("D-E3-INT4-ci", f"CI 95% ΔNLL [{low:.4f}; {high:.4f}]", low > 0 or high < 0, "a3/source_contrasts.csv"))
    return rows


def score_e1_e3(config: Config, results: Path) -> list[dict]:
    """Phán quyết của E1–E3, mỗi dự đoán một dòng.

    E1a, E1b dùng cực tiểu trên mẫu ``k_proj``; E1c cần nhiều tensor nên dùng 21 khối; E2, E3 dùng lượt GPU ``decompose``.
    """
    a3 = results / "a3"
    contrast = {r["contrast"]: r for r in read_csv_rows(a3 / "source_contrasts.csv")}
    harm = {r["variant"]: r for r in read_csv_rows(a3 / "source_harm.csv")}
    return [*score_e1(read_csv_rows(a3 / "threshold_minima.csv")), *score_e1c(read_csv_rows(a3 / "blocks_minima.csv")),
            *score_e2_e3(config, contrast, harm)]
