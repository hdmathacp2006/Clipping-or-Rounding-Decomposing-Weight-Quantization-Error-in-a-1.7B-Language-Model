"""Phán quyết M1–M12 theo đúng các ngưỡng bác bỏ ghi trong ``report/du_doan_bon_phuong_an.md`` trước khi chạy."""
from __future__ import annotations

from src.predictions.limits_verdicts import row, vi

GROUPED = ("group128_quant", "group128_asym", "sinq128")


def pct(percentile: float) -> str:
    """``P99,75``."""
    return f"P{100 * percentile:g}".replace(".", ",")


def score_minmax(criteria: dict, cells: dict) -> list[dict]:
    """M1–M3: MinMax INT4 có ngưỡng cắt."""
    tried = {p: r for (m, b, p), r in cells.items() if (m, b) == ("minmax", 4) and p < 1}
    best = min(tried, key=lambda p: tried[p]["dnll"])
    lowest, group = tried[best]["dnll"], cells["group128_quant", 4, 1.0]["dnll"]
    return [
        row("M1", f"tốt nhất ở {pct(best)}: ΔNLL {vi(lowest, 4)}", lowest < criteria["m1_dnll"], "four_thresholds"),
        row("M2", f"MinMax {pct(best)} {vi(lowest, 4)}; Group128 P100 {vi(group, 4)}", lowest > group, "four_thresholds"),
        row("M3", f"ngưỡng tốt nhất cho mô hình là {pct(best)}", best >= criteria["m3_lowest"], "four_thresholds")]


def score_curves(cells: dict) -> list[dict]:
    """M4: Asym và SINQ128 INT4 ở ba ngưỡng thấp."""
    gaps = {(m, p): cells[m, 4, p]["gap"] for m in GROUPED[1:] for p in (0.99, 0.995, 0.999)}
    shown = "; ".join(f"{m} {pct(p)} {vi(g, 4)}" for (m, p), g in gaps.items())
    return [row("M4", f"trừ P100: {shown}", all(g > 0 for g in gaps.values()), "four_thresholds")]


def score_sources(criteria: dict, tables: dict) -> list[dict]:
    """M5, M6: tỉ số tác hại trên mỗi đơn vị MSE."""
    cells = {(r["method"], r["bits"]): r for r in tables["four_sources"]}
    minmax, asym = cells["minmax", 4], cells["group128_asym", 4]
    shown = lambda r: f"k_clip/k_round {vi(r['ratio'], 2)} [{vi(r['ratio_low'], 2)}; {vi(r['ratio_high'], 2)}]"
    low, high = criteria["m6_ratio"]
    return [row("M5", shown(minmax), minmax["ratio_low"] > 1, "four_sources"),
            row("M6", shown(asym), asym["ratio_low"] > 1 and low <= asym["ratio"] <= high, "four_sources")]


def score_int8(criteria: dict, tables: dict, cells: dict) -> list[dict]:
    """M7–M10: ngưỡng và tám lưới ở INT8."""
    near = {m: min((r for (n, b, p), r in cells.items() if (n, b) == (m, 8) and p > 0.999), key=lambda r: r["percentile"])
            for m in (*GROUPED, "minmax")}
    gaps = {m: near[m]["gap"] for m in GROUPED}
    gain = -near["minmax"]["gap"] / cells["minmax", 8, 1.0]["dnll"]
    return [
        row("M7", "; ".join(f"{m} {pct(near[m]['percentile'])} {vi(g, 4)}" for m, g in gaps.items()),
            all(abs(g) <= criteria["m7_gap"] for g in gaps.values()), "four_thresholds"),
        row("M8", f"ΔNLL giảm {vi(100 * gain, 1)}%", gain >= criteria["m8_gain"], "four_thresholds"),
        *score_int8_grids({(r["first"], r["second"]): r for r in tables["four_grid_pairs"] if r["bits"] == 8})]


def score_int8_grids(pairs: dict) -> list[dict]:
    """M9, M10: tám lưới ở INT8. Thiếu lưới của một phương án thì ghi ``not_measured``, không chấm bằng phần đã có."""
    chain, against = [("sinq128", "group128_asym"), ("group128_asym", "group128_quant")], [(m, "minmax") for m in GROUPED]
    if not all(p in pairs for p in (*chain, *against)):
        return [dict(row(code, "thiếu lưới INT8 của phương án theo group", False, "four_grid_pairs"), verdict="not_measured") for code in ("M9", "M10")]
    order, worse = [pairs[p] for p in chain], [pairs[p] for p in against]
    return [
        row("M9", "; ".join(f"{r['first']} − {r['second']} {vi(r['mean'], 4)} [{vi(r['both_low'], 4)}; {vi(r['both_high'], 4)}]" for r in order),
            all(r["both_high"] < 0 for r in order), "four_grid_pairs"),
        row("M10", "; ".join(f"{r['first']} thấp hơn ở {r['cross_lower']}/{r['cross_pairs']} cặp" for r in worse),
            all(r["cross_lower"] == r["cross_pairs"] for r in worse), "four_grid_pairs")]


def score_formats(criteria: dict, tables: dict, cells: dict) -> list[dict]:
    """M11, M12: FP16 và INT8 chạy thật."""
    quality = {r["model"]: r for r in tables["format_quality"]}
    decode = next(r for r in tables["format_repeats"] if (r["task"], r["model"]) == ("decode", "int8_group128_quant"))
    ppl = quality["fp16"]["ppl"] - quality["fp32"]["ppl"]
    dnll = quality["int8"]["dnll"] - cells["group128_quant", 8, 1.0]["dnll"]
    return [row("M11", f"FP16 lệch PPL {vi(ppl, 4)}; INT8 lệch ΔNLL {vi(dnll, 4)}",
                abs(ppl) <= criteria["m11_ppl"] and abs(dnll) <= criteria["m11_dnll"], "format_quality"),
            row("M12", f"INT8 sinh token mất {vi(decode['lowest_ratio'], 2)}–{vi(decode['highest_ratio'], 2)} lần thời gian của BF16 qua {decode['runs']} lượt",
                decode["lowest_ratio"] > 1, "format_repeats")]


def score_four_methods(criteria: dict, tables: dict) -> list[dict]:
    """Mười hai phán quyết, theo thứ tự."""
    cells = {(r["method"], r["bits"], r["percentile"]): r for r in tables["four_thresholds"]}
    return [*score_minmax(criteria, cells), *score_curves(cells), *score_sources(criteria, tables), *score_int8(criteria, tables, cells),
            *score_formats(criteria, tables, cells)]
