"""Phán quyết H1–H12 theo đúng các ngưỡng bác bỏ ghi trong ``report/du_doan_han_che.md`` trước khi chạy."""
from __future__ import annotations

from src.core.scoring import verdict

ORDER = ("sinq128", "group128_asym", "group128_quant", "minmax")


def vi(value: float, digits: int = 3) -> str:
    """Số có dấu phẩy thập phân."""
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def _row(code: str, measured: str, holds: bool, source: str) -> dict:
    """Một dòng phán quyết."""
    return dict(experiment=code, measured=measured, verdict=verdict(holds), source=f"a3/{source}.csv")


def score_split(criteria: dict, tables: dict, gate: float) -> list[dict]:
    """H1–H4: sai số đầu ra thấp hơn nhờ đâu, và ba đối chứng trên mô hình."""
    whole = next(r for r in tables["limits_split_summary"] if (r["method"], r["projection"]) == ("sinq128", "all"))
    dnll = {r["variant"]: r["dnll"] for r in tables["limits_scores"] if r["study"] == "output_split"}
    moved = [v for k, v in dnll.items() if k.startswith("error_perm")]
    scales = [v for k, v in dnll.items() if k.startswith("scale_perm")]
    lost = (sum(moved) / len(moved) - dnll["sinq128"]) / (dnll["group128_asym"] - dnll["sinq128"])
    worse = sum(v > dnll["group128_asym"] for v in scales)
    gated = sum(r["kurtosis"] > gate for r in tables["limits_split"] if r["method"] == "sinq128")
    return [
        _row("H1", f"trung vị: chỗ đặt {vi(whole['median_d_place'])}, độ lớn {vi(whole['median_d_size'])}",
             -whole["median_d_place"] > -whole["median_d_size"], "limits_split_summary"),
        _row("H2", f"đảo cột sai số làm mất {vi(lost, 2)} lợi thế", lost >= criteria["h2_lost_share"], "limits_scores"),
        _row("H3", f"{worse}/{len(scales)} seed tệ hơn Asym; ΔNLL {'; '.join(vi(v) for v in scales)}", worse == len(scales), "limits_scores"),
        _row("H4", f"ΔNLL {vi(dnll['kurtosis_gate'], 4)} so với {vi(dnll['sinq128'], 4)}; {gated} ma trận bị bỏ cân bằng",
             dnll["kurtosis_gate"] > dnll["sinq128"], "limits_scores")]


def score_grids(criteria: dict, tables: dict) -> list[dict]:
    """H5–H7: tám lưới."""
    pair = {(r["first"], r["second"]): r for r in tables["limits_grid_pairs"]}
    best, zero = pair[("sinq128", "group128_asym")], pair[("group128_asym", "group128_quant")]
    low, high = criteria["h5_mean"]
    sds = [r["sd"] for r in tables["limits_grid_noise"]]
    shown = lambda r: f"trung bình {vi(r['mean'], 4)} [{vi(r['t_low'], 4)}; {vi(r['t_high'], 4)}], thấp hơn ở {r['same_seed_lower']}/{r['grids']} lưới"
    return [
        _row("H5", shown(best), best["same_seed_lower"] == best["grids"] and low <= best["mean"] <= high, "limits_grid_pairs"),
        _row("H6", shown(zero), zero["same_seed_lower"] >= criteria["h6_grids"] and zero["t_high"] < 0, "limits_grid_pairs"),
        _row("H7", f"độ lệch chuẩn {'; '.join(vi(s, 4) for s in sds)}",
             all(criteria["h7_sd"][0] <= s <= criteria["h7_sd"][1] for s in sds), "limits_grid_noise")]


def chosen_thresholds(scores: list[dict]) -> dict[str, float]:
    """Phân vị có ΔNLL thấp nhất trên tập validation của từng phương án."""
    best: dict[str, tuple[float, float]] = {}
    for r in scores:
        if r["study"] == "thresholds_choose":
            method, percentile = r["variant"].split("@")
            best[method] = min(best.get(method, (float("inf"), 0.0)), (r["dnll"], float(percentile) / 100))
    return {method: percentile for method, (_, percentile) in best.items()}


def score_thresholds(criteria: dict, tables: dict) -> list[dict]:
    """H8, H9: ngưỡng chọn trên validation và kiểm trên test."""
    picked = chosen_thresholds(tables["limits_scores"])
    gap = {r["variant"]: r["gap"] for r in tables["limits_scores"] if r["study"] == "thresholds_confirm" and r["variant"][-4:] != "@100"}
    near = {k: v for k, v in gap.items() if k.endswith("@99.99")}
    far = {k: v for k, v in gap.items() if k.endswith("@99.95")}
    text = lambda d: "; ".join(f"{k.split('@')[0]} {vi(v, 4)}" for k, v in d.items())
    return [
        _row("H8", "; ".join(f"{m} P{100 * p:g}".replace(".", ",") for m, p in picked.items()),
             all(p >= criteria["h8_lowest"] - 1e-12 for p in picked.values()), "limits_scores"),
        _row("H9", f"P99,99 − P100: {text(near)}; P99,95 − P100: {text(far)}",
             all(abs(v) < criteria["h9_gap"] for v in near.values()) and all(v > 0 for v in far.values()), "limits_scores")]


def score_contexts(tables: dict) -> list[dict]:
    """H10–H12: mô hình khác và văn bản khác."""
    rows, clipped, holds = [], [], True
    for code, where in (("H10", "SmolLM2-1.7B/WikiText-2"), ("H11", "Qwen3-1.7B-Base/C4")):
        here = {r["variant"]: r for r in tables["limits_scores"] if r["where"] == where}
        dnll = {m: here[f"{m}@100"]["dnll"] for m in ORDER}
        rows.append(_row(code, "; ".join(f"{m} {vi(v, 4)}" for m, v in dnll.items()), sorted(dnll, key=dnll.get) == list(ORDER), "limits_scores"))
        for percentile in ("99.5", "99.9"):
            r = here[f"group128_quant@{percentile}"]
            clipped.append(f"{where.split('/')[0 if code == 'H10' else 1]} P{percentile.replace('.', ',')} {vi(r['gap'], 4)} [{vi(r['gap_low'], 4)}; {vi(r['gap_high'], 4)}]")
            holds &= r["gap_low"] > 0
    return [*rows, _row("H12", "; ".join(clipped), holds, "limits_scores")]


def score_limits(criteria: dict, tables: dict, gate: float) -> list[dict]:
    """Mười hai phán quyết, theo thứ tự."""
    return [*score_split(criteria, tables, gate), *score_grids(criteria, tables), *score_thresholds(criteria, tables), *score_contexts(tables)]
