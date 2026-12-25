"""Thân bảng và dữ liệu hình của ``report/bao_cao.tex``, sinh từ ``results/`` bởi ``scripts/render_report.py``.

Không số nào trong các bảng và hình này được gõ tay; số gõ trong câu chữ thì ``src/reporting/traceability.py`` dò nguồn.
"""
from __future__ import annotations

import math
from pathlib import Path

from src.core.io import read_csv_rows
from src.experiments.timing_replay import TIMING_REPORT
from src.reporting.table_format import model_folder


METHODS = {"minmax": "MinMax", "group128_quant": "Group128", "group128_asym": "Group128Asym", "sinq128": "SINQ128"}
GRIDS = {"tensor": "minmax", "group": "group128_quant", "group_asym": "group128_asym", "sinq": "sinq128"}
SPACE = r"\addlinespace"


def number(value, spec: str) -> str:
    """Số có dấu phẩy thập phân và dấu trừ đúng kiểu; số làm tròn về 0 thì không mang dấu trừ."""
    text = format(float(value), spec)
    return (text if float(text) else text.lstrip("-")).replace(".", ",").replace("-", "−")


def power(value, digits: int = 2) -> str:
    """``1,35·10⁻⁵`` ở chế độ toán; số 0 giữ nguyên là 0."""
    if float(value) == 0:
        return "0"
    mantissa, exponent = f"{float(value):.{digits}e}".split("e")
    return rf"${mantissa.replace('.', ',')}\cdot10^{{{int(exponent)}}}$"


def interval(row: dict, keys: tuple[str, str], spec: str) -> str:
    """Khoảng ``[thấp; cao]`` từ hai cột ``keys`` của ``row``."""
    return f"[{number(row[keys[0]], spec)}; {number(row[keys[1]], spec)}]"


def percentile(value) -> str:
    """``0.9975`` → ``P99,75``."""
    return f"P{100 * float(value):g}".replace(".", ",")


def lines(rows: list) -> str:
    """Ghép các dòng ô (hoặc lệnh giãn dòng) thành thân của ``tabular``."""
    return "\n".join(row if isinstance(row, str) else " & ".join(row) + r" \\" for row in rows) + "\n"


def optimum(results: Path) -> list:
    """Bảng ngưỡng tối ưu của bốn phương án."""
    rows = []
    for bits in ("4", "8"):
        rows += [SPACE] * bool(rows)
        rows += [(f'{METHODS[r["method"]]} INT{bits}', percentile(r["median_p"]),
                  f'[{percentile(r["ci_low"])}; {percentile(r["ci_high"])}]', f'{percentile(r["min_p"])}–{percentile(r["max_p"])}',
                  number(100 * float(r["median_round_share"]), ".1f") + r"\%",
                  number(100 * float(r["median_gain_over_p100"]), ".1f" if float(r["median_gain_over_p100"]) > 0.01 else ".2f") + r"\%")
                 for r in read_csv_rows(results / "a3/tiles_summary.csv") if r["bits"] == bits]
    return rows


def model(results: Path) -> list:
    """Bảng PPL của các cấu hình."""
    folder = model_folder(results)
    runs = {r["method"]: r for r in read_csv_rows(folder / "format_comparison.csv")}
    pairs = {r["second"]: r for r in read_csv_rows(folder / "paired_ci.csv") if r["first"] == "fp32_reference"}
    size = lambda r: number(float(r["model_weight_bytes"]) / 1e9, ".2f")
    logits = lambda r: number(r["logits_relative_l2"], ".4f" if float(r["logits_relative_l2"]) < 1 else ".2f")
    rows: list = [("FP32 (đối chứng)", number(runs["fp32_reference"]["ppl"], ".3f"), "0", "0", "—", "—", "—", size(runs["fp32_reference"]))]
    for name, label in (("float16_storage", "FP16"), ("bfloat16_storage", "BF16")):
        rows.append((label, number(runs[name]["ppl"], ".3f"), "0", power(runs[name]["logits_relative_l2"], 1), "—", "—", "—", size(runs[name])))
    for bits in ("8", "4"):
        rows.append(SPACE)
        for method in reversed(METHODS):
            r, pair = runs[f"{method}_int{bits}"], pairs[f"{method}_int{bits}"]
            ppl = number(r["ppl"], ".3f") if float(r["ppl"]) < 1e4 else power(r["ppl"], 1)
            digits = ".4f" if float(pair["delta_nll_per_token"]) < 10 else ".1f"
            rows.append((f"INT{bits} {METHODS[method]}", ppl,
                         number(pair["delta_nll_per_token"], digits) + " " + interval(pair, ("ci_low", "ci_high"), digits), logits(r),
                         power(r["mse_clip"]), power(r["mse_round"]),
                         number(100 * float(r["clip_fraction"]), ".2f") + r"\%" if float(r["clip_fraction"]) else "0", size(r)))
    return rows


def harm(results: Path) -> list:
    """Bảng tác hại của riêng cắt và riêng làm tròn."""
    runs = {r["variant"]: r for r in read_csv_rows(results / "a3/source_harm.csv")}
    ratio = {r["contrast"]: r for r in read_csv_rows(results / "a3/source_contrasts.csv")}
    rows = []
    for method, name in (("group128", "Group128"), ("sinq128", "SINQ128")):
        for bits in ("4", "8"):
            clip, rounding = (runs[f"{method}_p9975_int{bits}_{kind}_only"] for kind in ("clip", "round"))
            k = ratio[f"{method}_p9975 INT{bits}: k_clip/k_round"]
            cell = lambda r: f'{number(r["dnll"], ".4f")} {interval(r, ("dnll_low", "dnll_high"), ".4f")}'
            rows.append((f"{name} INT{bits}", cell(clip), cell(rounding), power(float(clip["dnll"]) / float(clip["mse_clip"]), 1),
                         power(float(rounding["dnll"]) / float(rounding["mse_round"]), 1),
                         rf'\textbf{{{number(k["point"], ".1f")}}} {interval(k, ("low", "high"), ".1f")}'))
    return rows


def projections(results: Path) -> list:
    """Bảng ba phần của mức đổi sai số đầu ra, theo từng phép chiếu."""
    rows: list = []
    fit = {r["projection"]: r["median_column_input_r2"] for r in read_csv_rows(results / "a3/sinq_output_summary.csv") if r["bits"] == "4"}
    data = [r for r in read_csv_rows(results / "a3/limits_split_summary.csv") if r["method"] == "sinq128"]
    for r in sorted(data, key=lambda r: (r["projection"] != "all", float(r["median_output_ratio"]))):
        name = "Cả 196 ma trận" if r["projection"] == "all" else rf'\code{{{r["projection"].replace("_", chr(92) + "_")}}}'
        rows.append((name, number(r["median_output_ratio"], ".3f"), f'{r["output_lower"]}/{r["tensors"]}',
                     *(number(r[f"median_d_{part}"], ".3f") for part in ("size", "place", "correlation")), number(fit[r["projection"]], ".3f")))
        rows += [SPACE] * (r["projection"] == "all")
    return rows


def conditions(results: Path) -> list:
    """Bảng ΔNLL INT4 của bốn phương án khi đổi lưới, đổi mô hình hoặc đổi văn bản."""
    a3, methods = results / "a3", ("sinq128", "group128_asym", "group128_quant", "minmax")
    harm = {r["second"]: r for r in read_csv_rows(model_folder(results) / "paired_ci.csv") if r["first"] == "fp32_reference"}
    noise = {r["method"]: r for r in read_csv_rows(a3 / "limits_grid_noise.csv")}
    scores = {(r["where"], r["variant"]): r for r in read_csv_rows(a3 / "limits_scores.csv") if r["study"] == "generalize"}
    ppl = lambda where: number(math.exp(math.log(float(scores[where, "sinq128@100"]["ppl"])) - float(scores[where, "sinq128@100"]["dnll"])), ".2f")
    cell = lambda r: number(r["dnll"], ".4f" if float(r["dnll"]) < 1 else ".2f")
    base = read_csv_rows(model_folder(results) / "format_comparison.csv")
    fp32 = next(number(r["ppl"], ".2f") for r in base if r["method"] == "fp32_reference")
    rows = [("Qwen3-1.7B, WikiText-2", fp32, *(number(harm[f"{m}_int4"]["delta_nll_per_token"], ".4f" if m != "minmax" else ".2f") for m in methods)),
            ("— trung bình 8 lưới (SD)", fp32, *(f'{number(noise[m]["mean"], ".4f")} ({number(noise[m]["sd"], ".4f")})' if m in noise else "—" for m in methods))]
    for where, name in (("SmolLM2-1.7B/WikiText-2", "SmolLM2-1.7B, WikiText-2"), ("Qwen3-1.7B-Base/C4", "Qwen3-1.7B, C4 (trang web)")):
        rows.append((name, ppl(where), *(cell(scores[where, f"{m}@100"]) for m in methods)))
    return rows


def complexity(results: Path) -> list:
    """Bảng độ dốc thời gian và hằng số bộ nhớ."""
    large, orders = results / "tv3/large", {("select", "sinq128"): "$O(KN)$", ("quantize", "sinq128"): "$O(KN)$"}
    slopes, steps = ({(r["phase"], r["method"]): r for r in read_csv_rows(large / name)} for name in ("beyond_l3_slopes.csv", "cache_steps.csv"))
    memory = {(r["phase"], r["method"]): r for r in read_csv_rows(results / TIMING_REPORT / "memory_constant.csv")}
    rows: list = []
    for phase, name in (("select", "Chọn tham số"), ("quantize", "Quantization")):
        rows += [SPACE] * bool(rows)
        for method in METHODS:
            s, step, m = slopes[phase, method], steps[phase, method], memory[phase, method]
            rows.append((name if method == "minmax" else "", METHODS[method], orders.get((phase, method), "$O(N)$"),
                         f'{number(s["slope"], ".2f")} {interval(s, ("ci_low", "ci_high"), ".2f")}', number(m["theory_bytes_per_weight"], ".2f"),
                         number(m["measured_bytes_per_weight"], ".2f"), number(step["ns_inside_l2"], ".3g"), number(step["ns_beyond_l3"], ".3g")))
    return rows


def kernel(results: Path) -> list:
    """Bảng INT4 chạy thật trên GPU: bộ nhớ, chất lượng, thời gian cả mô hình và thời gian một phép nhân."""
    quality = {r["model"]: r for r in read_csv_rows(results / "a3/kernel_quality.csv")}
    speed = {(r["task"], r["model"]): float(r["median_seconds"]) for r in read_csv_rows(results / "a3/kernel_speed.csv")}
    rows = []
    for name, label in (("bf16", "BF16"), *((m, f"INT4 {METHODS[m]}") for m in ("group128_quant", "group128_asym", "sinq128"))):
        r = quality[name]
        rows.append((label, number(float(r["held_bytes"]) / 1e9, ".2f"), number(r["ppl"], ".3f"),
                     f'{number(r["dnll"], ".4f")} {interval(r, ("dnll_low", "dnll_high"), ".4f")}',
                     number(1e3 * speed["prefill", name], ".1f"), number(1e3 * speed["decode", name], ".1f"),
                     number(1e6 * speed["matmul_1", name], ".1f"), number(1e6 * speed["matmul_256", name], ".0f")))
    return rows


def sensitivity(results: Path) -> list:
    """Bảng ΔNLL dự báo từ khai triển bậc hai cạnh ΔNLL đo được của sáu biến thể."""
    names = {"group128": "Group128", "asym128": "Group128Asym", "sinq128": "SINQ128"}
    rows = []
    for r in sorted((r for r in read_csv_rows(results / "a3/sensitivity_variants.csv") if r["source"] == "full"), key=lambda r: float(r["measured"])):
        method, level = r["label"].split("_p")
        rows.append((f"{names[method]}, {percentile(float(level) / 100)}", number(r["first"], ".4f"), number(r["second"], ".4f"),
                     f'{number(r["predicted"], ".4f")} {interval(r, ("predicted_low", "predicted_high"), ".4f")}', number(r["measured"], ".4f"),
                     number(float(r["predicted"]) / float(r["measured"]), ".2f")))
    return rows


def tradeoff(results: Path) -> list:
    """Bảng được và mất: cỡ lưu, chi phí giải mã và ΔNLL của từng phương án."""
    decode = {r["method"]: r for r in read_csv_rows(results / TIMING_REPORT / "decode_cost.csv")}
    steps = {r["method"]: r for r in read_csv_rows(results / "tv3/large/cache_steps.csv") if r["phase"] == "quantize"}
    folder = model_folder(results)
    size = {r["method"]: float(r["model_weight_bytes"]) for r in read_csv_rows(folder / "format_comparison.csv")}
    harm = {r["second"]: r for r in read_csv_rows(folder / "paired_ci.csv") if r["first"] == "fp32_reference"}
    return [(name, number(decode[m]["bits_per_weight"], ".2f") if m in decode else "4,00", number(size[f"{m}_int4"] / 1e9, ".3f"),
             number(steps[m]["ns_beyond_l3"], ".3g"), number(decode[m]["time_over_symmetric"], ".2f") + "×" if m in decode else "—",
             number(harm[f"{m}_int4"]["delta_nll_per_token"], ".4f" if m != "minmax" else ".1f")) for m, name in METHODS.items()]


def comparisons(results: Path) -> list:
    """Bảng các phép so ghép cặp giữa hai phương án, có CI."""
    pairs = {(r["first"], r["second"]): r for r in read_csv_rows(model_folder(results) / "paired_ci.csv")}
    rows = []
    for first, second, name in (
            ("group128_asym_int4", "sinq128_int4", "SINQ128 − Group128Asym, INT4"),
            ("group128_asym_int4", "group128_quant_int4", "Group128 − Group128Asym, INT4"),
            ("group128_quant_int4", "minmax_int4", "MinMax − Group128, INT4"),
            ("group128_asym_int8", "sinq128_int8", "SINQ128 − Group128Asym, INT8"),
            ("group128_asym_int8", "group128_quant_int8", "Group128 − Group128Asym, INT8"),
            ("fp32_reference", "sinq128_int8", "SINQ128 INT8 − FP32")):
        r = pairs[first, second]
        digits = ".4f" if abs(float(r["delta_nll_per_token"])) < 1 else ".2f"
        rows.append((name, f'{number(r["delta_nll_per_token"], digits)} {interval(r, ("ci_low", "ci_high"), digits)}'))
    return rows


def coverage(results: Path) -> list:
    """Bảng độ phủ của CI."""
    data = {(r["scenario"], r["documents"], r["cluster_size"]): r for r in read_csv_rows(results / "tv3/coverage.csv")}
    chosen = [r for r in data.values() if (r["documents"] == "62" or (r["documents"] == "16" and r["scenario"] != "gaussian"))]
    names = {"gaussian": "Dữ liệu Gauss"}
    rows = []
    for r in chosen:
        cluster = f'cụm {r["cluster_size"]}' if r["cluster_size"] != "1" else "độc lập"
        rows.append((f'{names.get(r["scenario"], "Plasmode")}, {cluster}', r["documents"], number(100 * float(r["coverage"]), ".1f") + r"\% "
                     f'[{number(100 * float(r["wilson_low"]), ".1f")}; {number(100 * float(r["wilson_high"]), ".1f")}]'))
    return rows


TABLES = {"nguong": optimum, "mo_hinh": model, "tach_nguon": harm, "phep_chieu": projections, "dieu_kien": conditions, "do_phuc_tap": complexity,
          "kernel": kernel, "do_nhay": sensitivity, "tong_hop": tradeoff, "so_theo_cap": comparisons, "coverage": coverage}


def _data(header: tuple[str, ...], rows) -> str:
    """Tệp dữ liệu cách nhau bằng khoảng trắng cho pgfplots."""
    return "\n".join([" ".join(header), *(" ".join(str(v) for v in row) for row in rows)]) + "\n"


def _position(share_kept: str) -> float:
    """Hoành độ của hình ngưỡng: -log10 của phần trăm trọng số nằm ngoài ngưỡng; P100 đặt ở 4."""
    above = 100 * (1 - float(share_kept))
    return 4.0 if above < 1e-9 else round(-math.log10(above), 9)


def figure_data(results: Path) -> dict[str, str]:
    """Mỗi đường cong một tệp dữ liệu, pgfplots đọc."""
    a3, found = results / "a3", {}
    bands, best = read_csv_rows(a3 / "tiles_curve_bands.csv"), {(r["bits"], r["granularity"]): r for r in read_csv_rows(a3 / "tiles_summary.csv")}
    for bits, grid in best:
        name = f"nguong_{bits}_{GRIDS[grid]}"
        chosen = sorted((r for r in bands if (r["bits"], r["granularity"]) == (bits, grid)), key=lambda r: float(r["percentile"]))
        for source in ("clip", "round", "total"):
            points = [(_position(r["percentile"]), *(float(r[f"mse_{source}_p{q}"]) for q in (10, 50, 90))) for r in chosen]
            found[f"{name}_{source}"] = _data(("x", "y"), [(x, mid) for x, _, mid, _ in points if mid > 0])
            band = [(x, max(low, 1e-9), high) for x, low, _, high in points if high > 0]
            found[f"{name}_{source}_dai"] = _data(("x", "y"), [(x, high) for x, _, high in band] + [(x, low) for x, low, _ in reversed(band)])
        x = _position(best[bits, grid]["median_p"])
        found[f"{name}_pstar"] = _data(("x", "y"), [(x, 1e-7), (x, 1)])
    found["dau_ra"] = _data(("mse", "out"), [(r["mse_ratio"], r["output_ratio"]) for r in read_csv_rows(a3 / "sinq_output.csv") if r["bits"] == "4"])
    curve = {r["variant"]: r for r in read_csv_rows(a3 / "mechanism_variants.csv") if r["kind"] == "full"}
    found["mo_hinh_theo_nguong"] = _data(("x", "mse", "dnll", "minus", "plus"), [
        (i, 1e5 * float(r["mse"]), r["dnll"], float(r["dnll"]) - float(r["dnll_low"]), float(r["dnll_high"]) - float(r["dnll"]))
        for i, r in enumerate(curve[f"{n}_full"] for n in ("p99", "p99.5", "p99.75", "p99.9", "p99.95", "p100"))])
    timing = [r for r in read_csv_rows(results / "tv3/large/complexity_summary.csv") if r["phase"] == "quantize"]
    for method in METHODS:
        chosen = sorted((r for r in timing if r["method"] == method), key=lambda r: int(r["size"]))
        found[f"thoi_gian_{method}"] = _data(("n", "ms", "ns"), [(r["size"], 1e3 * float(r["median_seconds"]), r["ns_per_element"]) for r in chosen])
    reversal = read_csv_rows(a3 / "sinq_reversal.csv")
    percent = lambda r: (100 * float(r["relative_change"]), 100 * float(r["predicted_change"]))
    found["nghich_cot"] = _data(("x", "y", "rho"), [(r["column_ratio"], *percent(r)) for r in reversal if r["axis"] == "column_ratio"])
    found["nghich_dinh"] = _data(("x", "y", "rho"), [(i, *percent(r)) for i, r in enumerate(r for r in reversal if r["axis"] == "spike")])
    switch = sorted((r for r in read_csv_rows(a3 / "switch_summary.csv") if r["bits"] == "8"), key=lambda r: float(r["off_centre"]))
    found["nghich_d"] = _data(("d", "ratio", "minus", "plus", "predicted"), [
        (r["off_centre"], r["median_ratio"], float(r["median_ratio"]) - float(r["min_ratio"]), float(r["max_ratio"]) - float(r["median_ratio"]),
         r["predicted"]) for r in switch])
    return found


def generated_files(results: Path) -> dict[str, str]:
    """``{đường dẫn dưới report/latex: nội dung}`` của mọi bảng và tệp dữ liệu."""
    return {**{f"bang/{name}.tex": lines(build(results)) for name, build in TABLES.items()},
            **{f"data/{name}.dat": text for name, text in figure_data(results).items()}}
