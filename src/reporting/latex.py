"""Thân bảng và dữ liệu hình của ``report/bao_cao.tex``, sinh từ ``results/`` bởi ``scripts/render_report.py``.

Không số nào trong các bảng và hình này được gõ tay; số gõ trong câu chữ thì ``src/reporting/traceability.py`` dò nguồn.
Phụ trách: TV2.
"""
from __future__ import annotations

import math
from pathlib import Path

from src.core.io import read_csv_rows
from src.experiments.timing_replay import TIMING_REPORT
from src.reporting import latex_charts, latex_four_methods
from src.reporting.latex_charts import data_file as _data
from src.reporting.latex_format import METHODS, SPACE, interval, lines, number, percentile, power
from src.reporting.table_format import model_folder


GRIDS = {"tensor": "minmax", "group": "group128_quant", "group_asym": "group128_asym", "sinq": "sinq128"}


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
    seconds = lambda r: number(r["inference_seconds"], ".3f")
    rows: list = [("FP32 (đối chứng)", number(runs["fp32_reference"]["ppl"], ".3f"), "0", "0", "—", "—", seconds(runs["fp32_reference"]), size(runs["fp32_reference"]))]
    for name, label in (("float16_storage", "FP16"), ("bfloat16_storage", "BF16")):
        rows.append((label, number(runs[name]["ppl"], ".3f"), "0", power(runs[name]["logits_relative_l2"], 1), "—", "—", seconds(runs[name]), size(runs[name])))
    for bits in ("8", "4"):
        rows.append(SPACE)
        for method in reversed(METHODS):
            r, pair = runs[f"{method}_int{bits}"], pairs[f"{method}_int{bits}"]
            ppl = number(r["ppl"], ".3f") if float(r["ppl"]) < 1e4 else power(r["ppl"], 1)
            digits = ".4f" if float(pair["delta_nll_per_token"]) < 10 else ".1f"
            rows.append((f"INT{bits} {METHODS[method]}", ppl,
                         number(pair["delta_nll_per_token"], digits) + " " + interval(pair, ("ci_low", "ci_high"), digits), logits(r),
                         power(r["mse_clip"]), power(r["mse_round"]),
                         seconds(r), size(r)))
    return rows


def complexity(results: Path) -> list:
    """Bảng độ dốc của thời gian và của đỉnh bộ nhớ tạm, kèm hằng số bộ nhớ."""
    large, orders = results / "tv3/large", {("select", "sinq128"): "$O(KN)$", ("quantize", "sinq128"): "$O(KN)$"}
    slopes = {(r["phase"], r["method"]): r for r in read_csv_rows(large / "beyond_l3_slopes.csv")}
    memory = {(r["phase"], r["method"]): r for r in read_csv_rows(results / TIMING_REPORT / "memory_constant.csv")}
    growth = {(r["phase"], r["method"]): r["slope"] for r in read_csv_rows(large / "complexity_slopes.csv")
              if (r["metric"], r["minimum"]) == ("peak_traced_bytes", "262144")}
    again: dict = {}
    for r in read_csv_rows(results / "tv3/repeats/selection_summary.csv") + read_csv_rows(results / "tv3/repeats/repeat_summary.csv"):
        again.setdefault((r.get("phase", "quantize"), r["method"]), []).append(float(r["slope"]))
    rows: list = []
    for phase, name in (("select", "Chọn tham số"), ("quantize", "Quantization")):
        rows += [SPACE] * bool(rows)
        for method in METHODS:
            s, m = slopes[phase, method], memory[phase, method]
            rows.append((name if method == "minmax" else "", METHODS[method], orders.get((phase, method), "$O(N)$"),
                         f'{number(s["slope"], ".2f")} {interval(s, ("ci_low", "ci_high"), ".2f")}',
                         f'{number(min(again[phase, method]), ".2f")}–{number(max(again[phase, method]), ".2f")}',
                         number(growth[phase, method], ".3f"),
                         number(m["theory_bytes_per_weight"], ".2f"), number(m["measured_bytes_per_weight"], ".2f")))
    return rows


def sensitivity(results: Path) -> list:
    """Bảng ΔNLL dự báo từ khai triển bậc hai cạnh ΔNLL đo được của sáu biến thể."""
    names = {"group128": "Group128", "asym128": "Group128Asym", "sinq128": "SINQ128"}
    rows = []
    for r in sorted((r for r in read_csv_rows(results / "a3/sensitivity_variants.csv") if r["source"] == "full"), key=lambda r: float(r["measured"])):
        method, level = r["label"].split("_p")
        rows.append((f"{names[method]}, {percentile(float(level) / 100)}", number(r["first"], ".4f"), number(r["second"], ".4f"),
                     number(r["predicted"], ".4f"), number(r["measured"], ".4f")))
    return rows


def comparisons(results: Path) -> list:
    """Bảng các phép so ghép cặp: trên một lưới (CI theo tài liệu) và trung bình qua 8 lưới (CI theo lưới và tài liệu), kèm độ phủ của từng CI."""
    pairs = {(r["first"], r["second"]): r for r in read_csv_rows(model_folder(results) / "paired_ci.csv")}
    cover = {(r["second"], r["first"]): r["coverage"] for r in read_csv_rows(results / "tv3/coverage_pairs.csv") if r["documents"] == "62"}
    grids = {tuple(name if name == "fp32_reference" else f'{name}_int{r["bits"]}' for name in (r["second"], r["first"])): r
             for r in read_csv_rows(results / "a3/two_sources.csv")}
    share = lambda value: number(100 * float(value), ".1f") + r"\%"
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
        two = grids.get((first, second))
        rows.append((name, f'{number(r["delta_nll_per_token"], digits)} {interval(r, ("ci_low", "ci_high"), digits)}', share(cover[first, second]),
                     *((f'{number(two["mean"], digits)} {interval(two, ("both_low", "both_high"), digits)}', share(two["both_coverage"]))
                       if two else ("—", "—"))))
    return rows


def example(results: Path) -> list:
    """Bảng tóm tắt ví dụ 4×4: bước của từng hàng và sai số của bốn phương án."""
    rows = read_csv_rows(results / "a3/worked_example_rows.csv")
    found = []
    for r in read_csv_rows(results / "a3/worked_example_summary.csv"):
        steps = [number(s["step"], ".2f") for s in rows if s["method"] == r["method"]]
        found.append((METHODS[r["method"]], *steps, number(r["mse"], ".3f"), number(r["error_first_column"], ".2f"), number(r["error_other_columns"], ".2f")))
    return found


def example_cells(results: Path) -> list:
    """Lệnh vẽ từng ô sai số bình phương cho hình ``vi_du_sinq``: khung, hàng, cột, chữ, độ đậm (0–100)."""
    return [rf'\oloi{{{int(r["method"] == "sinq128")}}}{{{r["row"]}}}{{{r["column"]}}}{{{number(r["squared_error"], ".2f")}}}'
            rf'{{{min(100, round(100 * math.sqrt(float(r["squared_error"]) / 2.1)))}}}'
            for r in read_csv_rows(results / "a3/worked_example.csv") if r["method"] in ("group128_asym", "sinq128")]


TABLES = {"vi_du": example, "vi_du_o": example_cells,
          "nguong": optimum, "mo_hinh": model, "do_phuc_tap": complexity,
          "do_nhay": sensitivity, "so_theo_cap": comparisons,
          **latex_four_methods.TABLES}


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
    for method, rows in latex_four_methods.curves(results).items():
        header = ("x", "mse", "dnll", "minus", "plus")
        found[f"mo_hinh_{method}"] = _data(header, [r[:5] for r in rows])
        found[f"mo_hinh_{method}_mse"] = _data(header, [r[:5] for r in rows if r[5] == "1"])
        found[f"mo_hinh_{method}_dnll"] = _data(header, [r[:5] for r in rows if r[6] == "1"])
    timing = [r for r in read_csv_rows(results / "tv3/large/complexity_summary.csv") if r["phase"] == "quantize"]
    for method in METHODS:
        chosen = sorted((r for r in timing if r["method"] == method), key=lambda r: int(r["size"]))
        found[f"thoi_gian_{method}"] = _data(("n", "ms", "ns"), [(r["size"], 1e3 * float(r["median_seconds"]), r["ns_per_element"]) for r in chosen])
    reversal = read_csv_rows(a3 / "sinq_reversal.csv")
    percent = lambda r: (100 * float(r["relative_change"]), 100 * float(r["predicted_change"]))
    found["nghich_cot"] = _data(("x", "y", "rho"), [(r["column_ratio"], *percent(r)) for r in reversal if r["axis"] == "column_ratio"])
    spikes = [r for r in read_csv_rows(a3 / "reversal_controls.csv") if r["scales"] == "both"]
    for name, placement in (("nghich_dinh", "narrow"), ("nghich_dinh_lon", "wide")):
        found[name] = _data(("x", "y", "rho"), [(r["height"], *percent(r)) for r in spikes if r["placement"] == placement])
    switch = sorted((r for r in read_csv_rows(a3 / "switch_summary.csv") if r["bits"] == "8"), key=lambda r: float(r["off_centre"]))
    found["nghich_d"] = _data(("d", "ratio", "minus", "plus", "predicted"), [
        (r["off_centre"], r["median_ratio"], float(r["median_ratio"]) - float(r["min_ratio"]), float(r["max_ratio"]) - float(r["median_ratio"]),
         r["predicted"]) for r in switch])
    return found


def generated_files(results: Path) -> dict[str, str]:
    """``{đường dẫn dưới report/latex: nội dung}`` của mọi bảng và tệp dữ liệu."""
    return {**{f"bang/{name}.tex": lines(build(results)) for name, build in TABLES.items()},
            **{f"data/{name}.dat": text for name, text in {**figure_data(results), **latex_charts.chart_data(results)}.items()}}
