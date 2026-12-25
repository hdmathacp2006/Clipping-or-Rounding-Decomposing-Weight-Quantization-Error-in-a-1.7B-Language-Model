"""Phán quyết K1–K4 và R1–R6 theo đúng các ngưỡng bác bỏ ghi trong ``report/du_doan_kernel_do_nhay.md`` trước khi chạy."""
from __future__ import annotations

from src.predictions.limits_verdicts import row, vi

INT4 = ("sinq128", "group128_asym", "group128_quant")


def score_kernel(criteria: dict, tables: dict) -> list[dict]:
    """K1–K4: chất lượng, chi phí của scale cột, bộ nhớ và tốc độ khi chạy INT4 thật."""
    quality = {r["model"]: r for r in tables["kernel_quality"]}
    speed = {(r["task"], r["model"]): r for r in tables["kernel_speed"]}
    order = lambda column: sorted(INT4, key=lambda m: quality[m][column])
    gaps = [quality[m]["gap_to_restored"] for m in INT4]
    extra = [speed[task, "sinq128"]["over_asym"] - 1 for task in ("prefill", "decode")]
    sizes = [quality[m]["held_over_file"] - 1 for m in INT4]
    single = [speed["matmul_1", m]["over_bf16"] for m in INT4]
    gains = [1 - speed["decode", m]["over_bf16"] for m in INT4]
    shown = lambda values, scale=1, digits=3: "; ".join(vi(scale * v, digits) for v in values)
    return [
        row("K1", f"lệch ΔNLL {shown(gaps, digits=4)} (SINQ128; Group128Asym; Group128); thứ hạng {'giữ nguyên' if order('dnll') == order('restored_dnll') else 'đổi'}",
             max(map(abs, gaps)) <= criteria["k1_gap"] and order("dnll") == order("restored_dnll"), "kernel_quality"),
        row("K2", f"đọc cửa sổ {shown(extra[:1], 100, 1)}%; sinh token {shown(extra[1:], 100, 1)}%", max(extra) <= criteria["k2_overhead"], "kernel_speed"),
        row("K3", f"lệch dung lượng tệp {shown(sizes, 100, 1)}%", max(map(abs, sizes)) <= criteria["k3_gap"], "kernel_quality"),
        row("K4", f"một phép nhân bằng {shown(single, digits=2)} lần BF16; sinh token nhanh hơn {shown(gains, 100, 1)}%",
             max(single) < 1 and max(gains) < criteria["k4_gain"], "kernel_speed")]


def score_sensitivity(criteria: dict, tables: dict, mse: dict[str, dict], names: dict[str, str]) -> list[dict]:
    """R1–R6: khai triển bậc hai có xếp đúng thứ tự, đúng chỗ và đúng cỡ không. ``mse``: MSE cắt và làm tròn của các biến thể đã đo."""
    found = {(r["label"], r["source"]): r for r in tables["sensitivity_variants"]}
    whole = {label: r["predicted"] for (label, source), r in found.items() if source == "full"}
    order = ("sinq128_p100", "asym128_p100", "group128_p100")
    ratios = {}
    for label, name in names.items():
        clip, rounding = mse[f"{name}_clip_only"]["mse_clip"], mse[f"{name}_round_only"]["mse_round"]
        ratios[label] = (found[label, "clip"]["predicted"] / clip) / (found[label, "round"]["predicted"] / rounding)
    top = sorted(tables["sensitivity_tensors"], key=lambda r: -r["increase"])[:2]
    first = found["group128_p99.75", "clip"]
    share = whole["group128_p100"] / found["group128_p100", "full"]["measured"]
    low, high = criteria["r6_range"]
    return [
        row("R1", "; ".join(f"{label.split('_')[0]} {vi(whole[label], 4)}" for label in order), sorted(order, key=whole.get) == list(order), "sensitivity_variants"),
        row("R2", f"P100 {vi(whole['group128_p100'], 4)}; P99,9 {vi(whole['group128_p99.9'], 4)}", whole["group128_p99.9"] > whole["group128_p100"], "sensitivity_variants"),
        row("R3", "; ".join(f"{label.split('_')[0]} {vi(v, 1)} lần" for label, v in ratios.items()), min(ratios.values()) >= criteria["r3_ratio"], "sensitivity_variants"),
        row("R4", "; ".join(f"layer {r['layer']} {r['projection']} +{vi(r['increase'], 4)}" for r in top),
             (top[0]["layer"], top[0]["projection"]) == (criteria["r4_layer"], "down_proj"), "sensitivity_tensors"),
        row("R5", f"bậc một {vi(first['first'], 4)} [{vi(first['first_low'], 4)}; {vi(first['first_high'], 4)}]", first["first_low"] > 0, "sensitivity_variants"),
        row("R6", f"dự báo bằng {vi(share, 2)} lần ΔNLL đo được", low <= share <= high, "sensitivity_variants")]


def score_deployment(criteria: dict, tables: dict, mse: dict[str, dict], names: dict[str, str]) -> list[dict]:
    """Mười phán quyết, theo thứ tự."""
    return [*score_kernel(criteria, tables), *score_sensitivity(criteria, tables, mse, names)]
