"""Build the report's numerical tables from the replayed results; timings come from the saved run, not this one."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.complexity import TIMING_REPORT
from src.io import atomic_write_text, read_csv_rows


def table(title: str, source: str, columns: tuple[str, ...], rows) -> str:
    lines = [
        f"### {title}",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
        f"[Nguồn · {source}](../results/{source})",
    ]
    return "\n".join(lines)


def _short(value: str) -> str:
    return f"{float(value):.3g}" if value else "—"


def vn(value, spec: str) -> str:
    """Number with a decimal comma and a true minus sign."""
    return format(float(value), spec).replace(".", ",").replace("-", "−")


def _pct(value) -> str:
    return f"P{100 * float(value):g}".replace(".", ",")


NAMES = {"minmax": "MinMax (per-tensor)", "group128_quant": "Group128", "group128_asym": "Group128Asym", "sinq128": "SINQ128"}


def decision_table(results: Path) -> str:
    """Rule table 'measured trait X -> choose Y -> evidence Z -> price', computed from the CSVs.

    Rows on the zero-point use the 196 full tensors and real groups; the row on outliers and the two on SINQ128 use the
    counter-experiments, where one trait changes at a time.
    """
    a3 = results / "a3"
    tensors = {r["bits"]: r for r in read_csv_rows(a3 / "tensor_decision_summary.csv")}
    switch = {(r["bits"], float(r["off_centre"])): r for r in read_csv_rows(a3 / "switch_summary.csv")}
    decode = {r["method"]: r for r in read_csv_rows(results / "tv3/report_run/decode_cost.csv")}
    curve = {r["variant"]: r for r in read_csv_rows(a3 / "mechanism_variants.csv") if r["kind"] == "full"}
    density = {float(r["p_times_group"]): r for r in read_csv_rows(a3 / "outlier_reversal_summary.csv")
               if (r["group_size"], r["severity"], r["method"]) == ("128", "8", "group128_quant")}
    reversal = {(r["axis"], float(r["column_ratio"]), float(r["amplitude"])): r for r in read_csv_rows(a3 / "sinq_reversal.csv")}
    tiles = [r for r in read_csv_rows(a3 / "tiles_methods.csv") if r["bits"] == "4"]
    summary = {(r["bits"], r["granularity"]): r for r in read_csv_rows(a3 / "tiles_summary.csv")}
    output = next(r for r in read_csv_rows(a3 / "sinq_output_summary.csv") if (r["bits"], r["projection"]) == ("4", "all"))
    model = _model_folder(results)
    ppl = {r["method"]: float(r["ppl"]) for r in read_csv_rows(model / "format_comparison.csv")}
    pair = next(r for r in read_csv_rows(model / "paired_ci.csv") if (r["first"], r["second"]) == ("group128_asym_int4", "sinq128_int4"))
    clipped = next(r for r in read_csv_rows(a3 / "source_harm.csv") if r["variant"] == "sinq128_p9975_int4_full")
    if min((n for n in ppl if n.endswith("_int4")), key=ppl.get) != "sinq128_int4" or float(clipped["ppl"]) <= ppl["sinq128_int4"]:
        raise ValueError("The model-level evidence behind the decision table changed; revise its rows")
    mse_higher = int(output["tensors"]) - int(output["mse_lower"])
    if min(curve, key=lambda k: float(curve[k]["dnll"])) != "p100_full":
        raise ValueError("The evidence behind the decision table changed; revise its rows")
    point = float(switch[("8", 0.0)]["switch_point"])
    below, above = switch[("8", 0.04)], switch[("8", 0.05)]
    nearest = min((r for k, r in curve.items() if k != "p100_full"), key=lambda r: float(r["dnll"]))
    span = lambda bits: "–".join(vn(tensors[bits][k], ".2f") for k in ("min_asym_over_sym", "max_asym_over_sym"))
    slower = lambda method: (f'giải lượng tử INT4 chậm {vn(decode[method]["time_over_symmetric"], ".2f")} lần Group128 '
                             f'[{vn(decode[method]["ratio_low"], ".2f")}; {vn(decode[method]["ratio_high"], ".2f")}]'
                             if method in decode else "chi phí giải lượng tử chưa đo")
    change = lambda key: (f'{vn(100 * float(reversal[key]["relative_change"]), "+.0f")}% '
                          f'(Δ MSE [{vn(reversal[key]["ci_low"], ".2g")}; {vn(reversal[key]["ci_high"], ".2g")}])')
    agree = sum((float(r["predicted_sinq_over_asym"]) < 1) == (float(r["sinq_over_asym"]) < 1) for r in tiles)
    pays = {k: float(r["saved_share"]) > float(r["break_even_share"]) for k, r in density.items() if k > 0}
    sparse, dense = density[max(k for k in pays if pays[k])], density[min(k for k in pays if not pays[k])]
    rows = [
        (f'INT4, tối đa {vn(100 * float(sparse["groups_hit"]), ".0f")}% nhóm có trọng số 8σ', "Group128",
         f'MSE giảm {vn(100 * float(sparse["saved_share"]), ".0f")}% so với MinMax, cao hơn mức hòa vốn '
         f'{vn(100 * float(sparse["break_even_share"]), ".0f")}% (tổng hợp); 196/196 tensor Qwen: MinMax/Group128 ≥ '
         f'{vn(tensors["4"]["min_minmax_over_group"], ".1f")} lần', "+0,25 bit/trọng số"),
        (f'INT4, từ {vn(100 * float(dense["groups_hit"]), ".0f")}% nhóm có trọng số 8σ', "MinMax",
         f'Group128 chỉ còn giảm {vn(100 * float(dense["saved_share"]), ".0f")}% MSE, không bù được 0,25 bit (tổng hợp)',
         "Mất phần lợi nếu ngoại lai thưa đi"),
        (f"INT8, độ lệch tâm d ≥ {vn(point, '.2f')}", "Group128Asym",
         f'{tensors["8"]["asym_pays"]}/196 tensor: MSE Asym/đối xứng {span("8")}; điểm đổi đo được: {below["blocks_paying_back"]}/21 '
         f'khối ở d = 0,04, {above["blocks_paying_back"]}/21 ở d = 0,05', f'+0,0625 bit/trọng số; {slower("group128_asym")}'),
        (f"INT8, d < {vn(point, '.2f')}", "Group128",
         f'Khối thật ép d = 0: Asym/đối xứng {vn(switch[("8", 0.0)]["median_ratio"], ".2f")}, đáng thêm bit ở '
         f'{switch[("8", 0.0)]["blocks_paying_back"]}/21 khối', "Mất phần lợi của Asym nếu đo sai d"),
        ("INT4, mục tiêu là chất lượng mô hình, có dữ liệu chạy thử để đo sai số đầu ra", "SINQ128",
         f'PPL {vn(ppl["sinq128_int4"], ".2f")} so với {vn(ppl["group128_asym_int4"], ".2f")} của Asym, ΔNLL {vn(pair["delta_nll_per_token"], "+.3f")} '
         f'[{vn(pair["ci_low"], ".3f")}; {vn(pair["ci_high"], ".3f")}]; sai số đầu ra thấp hơn ở {output["output_lower"]}/{output["tensors"]} ma trận',
         f'Thêm một scale mỗi cột; {slower("sinq128")}'),
        ("Chỉ có trọng số; cột σ lớn cũng giữ cực trị của hàng: ρ < 1", "SINQ128",
         f'σ cột chênh 10 lần: MSE so với Asym {change(("column_ratio", 10.0, 0.0))}; dấu của ρ − 1 đúng ở {agree}/{len(tiles)} mảnh thật',
         "Như hàng trên"),
        ("Chỉ có trọng số; cực trị của hàng nằm ngoài các cột σ lớn: ρ > 1", "Group128Asym",
         f'Đỉnh 8σ ở cột σ nhỏ: MSE SINQ128 so với Asym {change(("spike", 4.0, 8.0))}',
         f'Có thể chọn sai: {output["output_lower_while_mse_higher"]}/{mse_higher} ma trận Qwen có MSE của SINQ128 cao hơn vẫn có sai số đầu ra thấp hơn'),
        ("INT4 theo nhóm, chọn ngưỡng cho mô hình", "P100 (không cắt)",
         f'SINQ128: PPL {vn(clipped["ppl"], ".2f")} ở P99,75 so với {vn(ppl["sinq128_int4"], ".2f")} ở P100. Group128: ΔNLL thấp nhất trong 6 ngưỡng; ngưỡng gần nhất, {nearest["variant"].removesuffix("_full").upper().replace(".", ",")}, thêm '
         f'{vn(nearest["gap_to_p100"], "+.3f")} [{vn(nearest["gap_low"], ".3f")}; {vn(nearest["gap_high"], ".3f")}]', "MSE trọng số cao hơn"),
        ("INT8 theo nhóm", "P100 (không cắt)",
         f'Ngưỡng tốt nhất chỉ giảm {vn(100 * max(float(summary[("8", g)]["median_gain_over_p100"]) for g in ("group", "group_asym", "sinq")), ".2f")}% '
         "MSE (trung vị 21 mảnh)", "—"),
    ]
    return table("Bảng quyết định: đo đặc tính của trọng số, rồi chọn", "a3/tensor_decision_summary.csv",
                 ("Đặc tính đo được", "Chọn", "Bằng chứng", "Giá phải trả"), rows) + (
        " · [switch_summary.csv](../results/a3/switch_summary.csv) · [sinq_reversal.csv](../results/a3/sinq_reversal.csv)"
        " · [tiles_methods.csv](../results/a3/tiles_methods.csv) · [mechanism_variants.csv](../results/a3/mechanism_variants.csv)"
        " · [outlier_reversal_summary.csv](../results/a3/outlier_reversal_summary.csv)\n\n"
        "ρ chỉ dự báo MSE trọng số, không dự báo sai số đầu ra. ρ = mean(r²)·mean(t²)/mean(s²): bình phương bước của SINQ128 chia cho của Group128Asym; r, t là scale hàng và cột, s là "
        "scale của Asym. Tính ρ chỉ cần chạy bước cân bằng, không cần lượng tử.")


def sinq_output_table(results: Path) -> str:
    """Output error of SINQ128 against Group128Asym on the real inputs of every matrix, INT4 and INT8."""
    rows = [(f'{"Mọi phép chiếu" if r["projection"] == "all" else r["projection"]} INT{r["bits"]}', f'{r["output_lower"]}/{r["tensors"]}',
             vn(r["median_output_ratio"], ".3f"), f'{r["mse_lower"]}/{r["tensors"]}', vn(r["median_mse_ratio"], ".3f"),
             vn(r["median_column_input_r2"], ".3f")) for r in read_csv_rows(results / "a3/sinq_output_summary.csv")
            if r["bits"] == "4" or r["projection"] == "all"]
    size = next(r for r in read_csv_rows(results / "a3/source_contrasts.csv") if "SINQ64" in r["contrast"])
    harm = {r["variant"]: r for r in read_csv_rows(results / "a3/source_harm.csv")}
    return table("SINQ128 so với Group128Asym trên 196 ma trận, đầu vào thật của mô hình", "a3/sinq_output_summary.csv",
                 ("Phép chiếu", "Sai số đầu ra thấp hơn", "Tỉ số đầu ra (trung vị)", "MSE trọng số thấp hơn", "Tỉ số MSE (trung vị)",
                  "R² giữa 1/σ cột và độ lớn đầu vào"), rows) + (
        f'\n\nNhóm 64 trọng số, INT4 (cỡ nhóm của paper): PPL SINQ {vn(harm["sinq64_int4_full"]["ppl"], ".2f")}, Asym '
        f'{vn(harm["group64_asym_int4_full"]["ppl"], ".2f")}; ΔNLL/token {vn(size["point"], "+.4f")} [{vn(size["low"], "+.4f")}; '
        f'{vn(size["high"], "+.4f")}] ([source_contrasts.csv](../results/a3/source_contrasts.csv)).')


def tiles_table(results: Path) -> str:
    """Main result: optimum percentile of the four methods on 21 full-height tiles."""
    ci = lambda r, low, high: f"[{_pct(r[low])}; {_pct(r[high])}]"
    rows = [(f'{NAMES[r["method"]]} INT{r["bits"]}', _pct(r["median_p"]), ci(r, "ci_low", "ci_high"), ci(r, "layer_ci_low", "layer_ci_high"),
             f'{_pct(r["min_p"])} – {_pct(r["max_p"])}', f'{vn(100 * float(r["median_round_share"]), ".1f")}%',
             f'{vn(100 * float(r["median_gain_over_p100"]), ".2f")}%') for r in read_csv_rows(results / "a3/tiles_summary.csv")]
    return table("Ngưỡng tối ưu p* trên 21 mảnh đủ hàng (3 lớp × 7 phép chiếu)", "a3/tiles_summary.csv",
                 ("Phương án", "Trung vị p*", "CI 95% (lấy lại mảnh)", "CI 95% (lấy lại lớp)", "Khoảng p*", "Phần tròn tại p*",
                  "MSE giảm so với P100"), rows)


def tile_methods_table(results: Path) -> str:
    """Unclipped weight MSE of SINQ128 against Group128Asym on both tile sets."""
    data, rows = read_csv_rows(results / "a3/tiles_methods.csv"), []
    for name, label in (("tiles", "Lớp 0, 13, 27"), ("tiles_holdout", "Lớp 3, 15, 24 (giữ lại)")):
        for bits in ("4", "8"):
            part = [r for r in data if (r["tile_set"], r["bits"]) == (name, bits)]
            ratio = np.array([float(r["sinq_over_asym"]) for r in part])
            error = max(abs(float(r["predicted_sinq_over_asym"]) / float(r["sinq_over_asym"]) - 1) for r in part)
            rows.append((label, f"INT{bits}", f"{(ratio < 1).sum()}/{len(part)}", f'{vn(np.median(ratio), ".3f")}',
                         f'{vn(ratio.min(), ".3f")} – {vn(ratio.max(), ".3f")}', f'{vn(100 * error, ".1f")}%'))
    return table("MSE trọng số của SINQ128 so với Group128Asym (P100)", "a3/tiles_methods.csv",
                 ("Tập", "Bit", "Mảnh SINQ128 thấp hơn", "Tỉ số trung vị", "Khoảng tỉ số", "Sai số lớn nhất của công thức ρ"), rows)


def sinq_reversal_table(results: Path) -> str:
    """Counter-experiment: one trait of a synthetic tile changes at a time, 30 paired seeds."""
    data = {(r["axis"], float(r["column_ratio"]), float(r["amplitude"])): r for r in read_csv_rows(results / "a3/sinq_reversal.csv")}
    label = {"column_ratio": lambda r: f'σ cột chênh κ = {float(r["column_ratio"]):g} lần',
             "outlier": lambda r: f'κ = 1, 8 ngoại lai {float(r["amplitude"]):g}σ',
             "spike": lambda r: f'64 cột σ lớn, đỉnh {float(r["amplitude"]):g}σ ở cột khác'}
    rows = [(label[r["axis"]](r), vn(100 * float(r["relative_change"]), "+.1f") + "%", vn(100 * float(r["predicted_change"]), "+.1f") + "%",
             f'[{vn(r["ci_low"], ".2g")}; {vn(r["ci_high"], ".2g")}]',
             {"sinq128": "SINQ128", "group128_asym": "Group128Asym", "uncertain": "Chưa phân biệt"}[r["winner"]]) for r in data.values()]
    return table("Thí nghiệm nghịch của SINQ128: MSE so với Group128Asym (INT4, 30 seed ghép cặp)", "a3/sinq_reversal.csv",
                 ("Đặc tính bị đổi", "MSE thay đổi", "Công thức ρ dự báo", "CI 95% của Δ MSE", "MSE thấp hơn"), rows)


def sinq_traits_table(results: Path) -> str:
    """Which trait of a real tile goes with a lower MSE of SINQ128? (exploratory)"""
    names = {"extreme_share": "Phần cực trị hàng nằm ở 8 cột σ lớn nhất", "column_ratio": "σ cột lớn nhất / nhỏ nhất",
             "imbalance_before": "Mất cân bằng I trước khi chạy", "predicted_sinq_over_asym": "Công thức ρ"}
    data = {(r["trait"], r["tile_set"]): r for r in read_csv_rows(results / "a3/sinq_traits.csv")}
    rows = [(label, *(vn(data[trait, s]["spearman"], ".2f") for s in ("tiles", "tiles_holdout")),
             f'{vn(data[trait, "both"]["spearman"], ".2f")} [{vn(data[trait, "both"]["ci_low"], ".2f")}; {vn(data[trait, "both"]["ci_high"], ".2f")}]')
            for trait, label in names.items()]
    return table("Tương quan Spearman với MSE SINQ128/Asym, INT4 (khảo sát, chọn đặc tính sau khi thấy số)", "a3/sinq_traits.csv",
                 ("Đặc tính của mảnh", "21 mảnh lớp 0, 13, 27", "21 mảnh giữ lại", "Cả 42, CI 95%"), rows)


def sinq_verdicts_table(results: Path) -> str:
    rows = [(r["experiment"], r["prediction"], r["measured"], VERDICT[r["verdict"]]) for r in read_csv_rows(results / "a3/sinq_verdicts.csv")]
    return table("Dự đoán S1–S6 (du_doan_sinq.md, AI viết)", "a3/sinq_verdicts.csv", ("Mã", "Dự đoán", "Đo được", "Kết quả"), rows)


def switch_table(results: Path) -> str:
    """MSE_asym / MSE_sym of real groups forced to off-centre d, next to the step-size formula."""
    data = {(r["bits"], float(r["off_centre"])): r for r in read_csv_rows(results / "a3/switch_summary.csv")}
    rows = [(vn(d, "g"), *(cell for bits in ("4", "8") for r in [data[bits, d]] for cell in (
        vn(r["predicted"], ".3f"), f'{vn(r["median_ratio"], ".3f")} [{vn(r["min_ratio"], ".3f")}; {vn(r["max_ratio"], ".3f")}]',
        f'{r["blocks_paying_back"]}/21'))) for d in (0.0, 0.02, 0.04, 0.05, 0.1)]
    return table("Thí nghiệm nghịch: MSE Asym/đối xứng khi ép độ lệch tâm d trên nhóm thật (trung vị [min; max] 21 khối)",
                 "a3/switch_summary.csv", ("d", "INT4 dự báo", "INT4 đo", "Đáng thêm bit", "INT8 dự báo", "INT8 đo", "Đáng thêm bit"), rows)


def threshold_curve_table(results: Path) -> str:
    """Model-level cost of each Group128 INT4 threshold: weight MSE and dNLL disagree on the optimum."""
    curve = sorted((r for r in read_csv_rows(results / "a3/mechanism_variants.csv") if r["kind"] == "full"),
                   key=lambda r: float(r["variant"][1:].removesuffix("_full")))
    rows = [(r["variant"].removesuffix("_full").upper().replace(".", ","), vn(1e5 * float(r["mse"]), ".3f"), vn(r["ppl"], ".2f"),
             f'{vn(r["dnll"], ".4f")} [{vn(r["dnll_low"], ".4f")}; {vn(r["dnll_high"], ".4f")}]') for r in curve]
    return table("Group128 INT4 theo ngưỡng trên toàn mô hình (GPU, 62 tài liệu, CI 95% ghép cặp)", "a3/mechanism_variants.csv",
                 ("Ngưỡng", "MSE trọng số (×10⁻⁵)", "PPL", "ΔNLL/token so với FP32"), rows)


def mechanism_table(results: Path) -> str:
    """Where the P99.9 - P100 gap G comes from: controls, projections and single layers."""
    v = {r["variant"]: r for r in read_csv_rows(results / "a3/mechanism_variants.csv")}
    gap = float(v["p99.9_full"]["gap_to_p100"])
    layers = sorted((r for r in v.values() if r["kind"] == "layer"), key=lambda r: -float(r["gap_to_p100"]))
    where = lambda r: r["variant"].rsplit("_L", 1)[1]
    group = lambda kind: [r for r in v.values() if r["kind"] == kind]
    single = [("P99,9 ở mọi nơi (G)", v["p99.9_full"]), ("P99,9, giữ đúng trọng số lớn nhất mỗi nhóm", v["p99.9_exact_top"]),
              ("P99,9 chỉ ở down_proj", v["p99.9_only_down_proj"]), ("P99,9 trừ down_proj", v["p99.9_except_down_proj"]),
              *((f"P99,9 chỉ ở down_proj lớp {where(r)}", r) for r in layers[:2]),
              ("P99,9 trừ down_proj lớp 2", v["p99.9_except_down_proj_L2"])]
    rows = [(name, vn(1e5 * float(r["mse"]), ".3f"), f'{vn(r["gap_to_p100"], "+.4f")} [{vn(r["gap_low"], "+.4f")}; {vn(r["gap_high"], "+.4f")}]',
             f'{100 * float(r["gap_to_p100"]) / gap:.0f}%') for name, r in single]
    for name, kind in (("Bước P100 × 0,98 … 1,02 (6 lượt, min … max)", "factor"), ("Xáo ngưỡng giữa các nhóm (4 seed, min … max)", "shuffled")):
        gaps, mse = ([scale * float(r[k]) for r in group(kind)] for k, scale in (("gap_to_p100", 1), ("mse", 1e5)))
        rows.append((name, " … ".join(dict.fromkeys(vn(f(mse), ".3f") for f in (min, max))),
                     f"{vn(min(gaps), '+.4f')} … {vn(max(gaps), '+.4f')}", f"{100 * min(gaps) / gap:.0f}–{100 * max(gaps) / gap:.0f}%"))
    return table("Khoảng chênh ΔNLL so với P100 đến từ đâu (Group128 INT4)", "a3/mechanism_variants.csv",
                 ("Biến thể", "MSE (×10⁻⁵)", "ΔNLL − ΔNLL(P100), CI 95%", "Phần của G"), rows)


def week8_table(results: Path) -> str:
    """The seven predictions committed in week 8 (report/du_doan.md), the only ones dated before the data."""
    rows = [(r["prediction"], r["statement"], r["measured"].replace("|", "/"), VERDICT.get(r["verdict"], r["verdict"]))
            for r in read_csv_rows(results / "a3/week8_verdicts.csv")]
    return table("Đối chiếu 7 dự đoán tuần 8 (du_doan.md)", "a3/week8_verdicts.csv", ("Mã", "Dự đoán", "Đo được", "Kết quả"), rows)


def p999_verdicts_table(results: Path) -> str:
    rows = [(r["prediction"], r["statement"], r["measured"].replace("|", "/"), r["verdict"].replace("Sai", "**Sai**"))
            for r in read_csv_rows(results / "a3/mechanism_verdicts.csv")]
    return table("Dự đoán P1–P7 và Q1–Q4 (giao_thuc_P999.md, AI viết)", "a3/mechanism_verdicts.csv",
                 ("Mã", "Dự đoán", "Đo được", "Kết quả"), rows)


def traits_table(results: Path) -> str:
    """Where the fixture and the 196 real Qwen tensors sit on the axes of the decision table."""
    rows = [(f'fixture {r["tensor"]}', f'{float(r["max_abs_over_sigma"]):.3g}', f'{float(r["pG_ge_4sigma"]):.3g}', "—")
            for r in read_csv_rows(results / "a3/fixture_traits.csv")]
    qwen = [r for r in read_csv_rows(results / "a3/tensor_decision.csv") if r["bits"] == "4"]
    spread = lambda key: "/".join(f"{q:.3g}" for q in np.quantile([float(r[key]) for r in qwen], [0.1, 0.5, 0.9]))
    rows.append((f"Qwen, {len(qwen)} tensor đầy đủ (P10/P50/P90)", *map(spread, ("max_abs_over_sigma", "pG_ge_4sigma", "off_centre"))))
    return table("Đặc tính đo được của tensor thật", "a3/tensor_decision.csv",
                 ("Tensor", "max abs(w)/σ", "pG (abs(w) ≥ 4σ)", "Độ lệch tâm d"), rows) + (
        " · [fixture_traits.csv](../results/a3/fixture_traits.csv)")


def dequant_table(results: Path) -> str:
    """Restore-to-FP32 cost per storage format: slope, ns/weight and throughput at the largest N."""
    cost = read_csv_rows(results / TIMING_REPORT / "dequant_cost.csv")
    slopes = read_csv_rows(results / TIMING_REPORT / "dequant_slopes.csv")
    largest = max(int(r["size"]) for r in cost)
    rows = []
    for name in dict.fromkeys(r["format"] for r in cost):
        fits = sorted((r for r in slopes if r["format"] == name), key=lambda r: int(r["minimum"]))
        big = next(r for r in cost if r["format"] == name and int(r["size"]) == largest)
        rows.append((name, " / ".join(f'{float(r["slope"]):.3f}' for r in fits),
                     f'{float(big["ns_per_element"]):.3g}', f'{float(big["bytes_per_second"]) / 1e9:.3g}'))
    return table(f"Giải lượng tử về FP32 (độ dốc toàn dải / dải lớn; N = {largest:,})", "tv3/report_run/dequant_cost.csv",
                 ("Định dạng", "Độ dốc", "ns/trọng số", "GB/s"), rows) + (
        " · [dequant_slopes.csv](../results/tv3/report_run/dequant_slopes.csv)")


def study_tables(results: Path) -> dict[str, str]:
    data = {name: read_csv_rows(results / "a3" / f"{name}.csv") for name in
            ("threshold_minima", "method_comparison", "outlier_reversal_summary", "float_storage", "threshold_uncertainty")}
    return {
        "threshold": table("Cực tiểu trên lưới phân vị", "a3/threshold_minima.csv",
                           ("Mẫu", "Bit", "Lưới", "Phân vị", "MSE cắt", "MSE tròn", "MSE tổng"),
                           ((r["case"], r["bits"], r["granularity"], f'P{float(r["percentile"])*100:g}',
                             r["mse_clip"], r["mse_round"], r["mse_total"])
                            for r in data["threshold_minima"] if r["case"] == "original")),
        "methods": table("Ba phương án không cần cả cột, INT4 trên fixture", "a3/method_comparison.csv",
                         ("Phương án", "Mẫu", "MSE cắt", "MSE tròn", "MSE tổng", "Tỉ lệ về mã 0"),
                         ((r["method"], r["case"], _short(r["mse_clip"]), _short(r["mse_round"]), _short(r["mse_total"]),
                           f'{float(r["zero_code_fraction"]):.1%}')
                          for r in data["method_comparison"] if r["bits"] == "4" and r["case"] == "original")),
        "density": table("Mật độ ngoại lai và lợi thế theo nhóm (G = 128, INT4, tổng hợp)", "a3/outlier_reversal_summary.csv",
                         ("Biên độ/σ", "pG", "Nhóm có ngoại lai", "MSE Group128/MinMax", "MSE Asym/MinMax", "Δ MSE Group128 − MinMax, CI 95%"),
                         ((r["severity"], r["p_times_group"], f'{float(r["groups_hit"]):.1%}', f'{1 - float(r["saved_share"]):.3f}',
                           f'{1 - float(asym["saved_share"]):.3f}',
                           f'{float(r["delta_vs_minmax"]):.3g} [{float(r["ci_low"]):.3g}; {float(r["ci_high"]):.3g}]')
                          for r in data["outlier_reversal_summary"] if (r["group_size"], r["method"]) == ("128", "group128_quant")
                          for asym in data["outlier_reversal_summary"] if asym["method"] == "group128_asym"
                          and all(asym[k] == r[k] for k in ("severity", "p_times_group", "group_size")))),
        "float": table("Kiểm sai số làm tròn của lưu trữ dấu phẩy động", "a3/float_storage.csv",
                       ("Mẫu", "Định dạng", "Unit roundoff", "Số đổi", "Tràn", "Vi phạm cận"),
                       ((r["case"], r["method"], r["unit_roundoff"], r["changed"], r["total_overflow"], r["bound_violations"])
                        for r in data["float_storage"])),
        "threshold_ci": table("CI percentile cho vị trí ngưỡng đối xứng per-tensor", "a3/threshold_uncertainty.csv",
                              ("Bit", "Số hàng", "Ngưỡng", "CI 95%", "Lượt"),
                              ((r["bits"], r["rows"], f'{float(r["best_threshold"]):.5g}',
                                f'[{float(r["ci_low"]):.5g}; {float(r["ci_high"]):.5g}]', r["draws"])
                               for r in data["threshold_uncertainty"])),
    }


def complexity_table(results: Path) -> str:
    """One row per method and phase: time order and slope (CI), memory constant c, and the cache step."""
    source = "tv3/report_run/complexity_slopes.csv"
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in read_csv_rows(results / source):
        groups.setdefault((row["method"], row["phase"]), []).append(row)
    memory = {(r["method"], r["phase"]): r for r in read_csv_rows(results / "tv3/report_run/memory_constant.csv")}
    cache = read_csv_rows(results / "tv3/report_run/cache_levels.csv")
    timing = read_csv_rows(results / "tv3/report_run/complexity_summary.csv")
    rows = []
    for key, group in groups.items():
        time = sorted((r for r in group if r["metric"] == "seconds"), key=lambda r: int(r["minimum"]))
        traced = sorted((r for r in group if r["metric"] == "peak_traced_bytes"), key=lambda r: int(r["minimum"]))
        slope = " / ".join(f'{float(r["slope"]):.2f}' for r in time)
        if time[-1].get("ci_low"):
            slope += f' [{float(time[-1]["ci_low"]):.2f}; {float(time[-1]["ci_high"]):.2f}]'
        levels = {c["level"]: float(c["crossing_n"]) for c in cache if (c["method"], c["phase"]) == key}
        ns = [(int(s["size"]), float(s["ns_per_element"])) for s in timing if (s["method"], s["phase"]) == key]
        # median ns/weight with the working set inside L2 versus beyond L3: a cache step shows a ratio > 1
        inside = [v for n, v in ns if n < levels.get("L2", 0)]
        beyond = [v for n, v in ns if n > levels.get("L3", float("inf"))]
        step = f"{np.median(inside):.3g} / {np.median(beyond):.3g}" if inside and beyond else "—"
        m = memory.get(key)
        rows.append((*key, "O(N·R)" if key[0] == "sinq128" else "O(N)", slope,
                     f'{float(traced[-1]["slope"]):.3f}',
                     f'{float(m["theory_bytes_per_weight"]):.2f} / {float(m["measured_bytes_per_weight"]):.2f}' if m else "—",
                     f'{levels["L3"]:,.0f}' if "L3" in levels else "—", step))
    return table("Thời gian, bộ nhớ và bộ đệm theo N (độ dốc toàn dải / dải lớn, CI 95% bootstrap lần lặp)", source,
                 ("Phương án", "Pha", "Bậc thời gian", "Độ dốc thời gian", "Độ dốc cấp phát", "c lý thuyết / đo (B/trọng số)",
                  "N vượt L3", "ns/trọng số trong L2 / ngoài L3"), rows) + (
        " · [memory_constant.csv](../results/tv3/report_run/memory_constant.csv) · [cache_levels.csv](../results/tv3/report_run/cache_levels.csv)"
        " · [complexity_summary.csv](../results/tv3/report_run/complexity_summary.csv)")


def _model_folder(results: Path) -> Path:
    """Result folder of the latest full matrix run."""
    return sorted(results.glob("matrix/*/full/format_comparison.csv"))[-1].parent


def gpu_tables(results: Path) -> dict[str, str]:
    folders = sorted(results.glob("matrix/*/full/format_comparison.csv"))
    if not folders:
        return {}
    path = folders[-1]
    ci_path = path.with_name("paired_ci.csv")
    model = table("Chất lượng và chi phí lưu trữ cấp mô hình", path.relative_to(results).as_posix(),
                  ("Cấu hình", "PPL", "MSE cắt", "MSE tròn", "Phần cắt / MSE", "Trọng số bị cắt",
                   "Byte trọng số", "Forward (s)"),
                  ((r["method"], f'{float(r["ppl"]):.5g}', _short(r["mse_clip"]), _short(r["mse_round"]),
                    f'{float(r["mse_clip"]) / float(r["mse_total"]):.1%}' if r["mse_total"] else "—",
                    f'{float(r["clip_fraction"]):.4%}' if r.get("clip_fraction") else "—",
                    r["model_weight_bytes"], f'{float(r["inference_seconds"]):.4f}')
                   for r in read_csv_rows(path)))
    selected_pairs = {
        frozenset(pair) for pair in (
            ("fp32_reference", "group128_quant_int4"), ("fp32_reference", "group128_quant_int8"),
            ("fp32_reference", "group128_asym_int4"), ("group128_asym_int4", "group128_quant_int4"),
            ("sinq128_int4", "group128_asym_int4"), ("sinq128_int8", "group128_asym_int8"),
            ("group128_quant_int4", "minmax_int4"),
            ("float16_storage", "bfloat16_storage"),
        )
    }
    model_ci = table("CI ghép cặp theo tài liệu", ci_path.relative_to(results).as_posix(),
                     ("A", "B", "Số tài liệu", "Δ NLL/token (B − A)", "CI 95%"),
                     ((r["first"], r["second"], r["documents"], f'{float(r["delta_nll_per_token"]):+.5f}',
                       f'[{float(r["ci_low"]):+.5f}; {float(r["ci_high"]):+.5f}]')
                      for r in read_csv_rows(ci_path) if frozenset((r["first"], r["second"])) in selected_pairs))
    return {"model": model, "model_ci": model_ci}


def sources_table(results: Path) -> str:
    """Directly measured harm of clipping alone and rounding alone (GPU, paired document CI)."""
    harm = {r["variant"]: r for r in read_csv_rows(results / "a3/source_harm.csv")}
    contrasts = {r["contrast"]: r for r in read_csv_rows(results / "a3/source_contrasts.csv")}

    def dnll(key: str) -> str:
        r = harm[key]
        return f'{float(r["dnll"]):+.4f} [{float(r["dnll_low"]):+.4f}; {float(r["dnll_high"]):+.4f}]'

    rows = []
    for label, name in (("group128_p9975", "Group128@P99,75"), ("sinq128_p9975", "SINQ128@P99,75")):
        if f"{label}_int4_clip_only" not in harm:
            continue
        for bits in (4, 8):
            clip, rnd = f"{label}_int{bits}_clip_only", f"{label}_int{bits}_round_only"
            ratio = contrasts[f"{label} INT{bits}: k_clip/k_round"]
            rows.append((f"{name} INT{bits}", f'{float(harm[clip]["mse"]):.3g}', dnll(clip),
                         f'{float(harm[rnd]["mse"]):.3g}', dnll(rnd),
                         f'{float(ratio["point"]):.3g} [{float(ratio["low"]):.3g}; {float(ratio["high"]):.3g}]'))
    return table("Tác hại đo trực tiếp: chỉ cắt và chỉ làm tròn (GPU, 62 tài liệu, CI 95% ghép cặp)",
                 "a3/source_harm.csv",
                 ("Phương án", "MSE chỉ cắt", "ΔNLL/token chỉ cắt", "MSE chỉ tròn", "ΔNLL/token chỉ tròn",
                  "k_cắt / k_tròn"), rows)


def k_rule_table(results: Path) -> str:
    """Threshold that minimises k·MSE_clip + MSE_round + MSE_cross over the 21 blocks, k from the GPU run."""
    names = {"mse_min": "k = 1 (cực tiểu MSE)", "k_low": "k cận dưới CI", "k_point": "k điểm", "k_high": "k cận trên CI"}
    rows = [(f'{r["source"]} INT{r["bits"]}', names[r["k_choice"]], f'{float(r["k"]):.3g}', _pct(r["median_p"]),
             f'{_pct(r["min_p"])} – {_pct(r["max_p"])}', f'{float(r["share_p100"]):.0%}',
             f'{float(r["superadditive_dnll"]):+.3f}')
            for r in read_csv_rows(results / "a3/k_rule.csv") if r["k_choice"] in ("mse_min", "k_point")]
    return table("Quy tắc k: cực tiểu k·MSE cắt + MSE tròn + MSE chéo trên 21 khối (hai đầu CI của k: xem CSV)", "a3/k_rule.csv",
                 ("Nguồn k", "Lựa chọn", "k", "Trung vị p*_k", "Khoảng", "p*_k = P100", "ΔNLL siêu cộng tính"), rows)


def signal_table(results: Path) -> str:
    """Correlation of each error source's layer output with the signal W·x, and the one-layer interaction."""
    rows = [(f'{r["method"]} INT{r["bits"]}', f'{float(r["clip_fraction_median"]):.2%}',
             f'{float(r["corr_output_clip_median"]):+.3f} [{float(r["corr_output_clip_min"]):+.2f}; {float(r["corr_output_clip_max"]):+.2f}]',
             f'{float(r["corr_output_round_median"]):+.3f} [{float(r["corr_output_round_min"]):+.2f}; {float(r["corr_output_round_max"]):+.2f}]',
             f'{float(r["interaction_ratio_median"]):.4f}')
            for r in read_csv_rows(results / "a3/signal_correlation_summary.csv")]
    return table("Sai số đầu ra một lớp y = E·x so với tín hiệu W·x (21 khối, 64 đầu vào N(0, I))",
                 "a3/signal_correlation_summary.csv",
                 ("Phương án", "Tỉ lệ bị cắt", "corr(y_cắt, Wx) trung vị [min; max]",
                  "corr(y_tròn, Wx) trung vị [min; max]", "R tương tác"), rows)


def bounds_table(results: Path) -> str:
    """Floating-point checks: SSE identity residual vs γ bound (float64), float32 restore vs 2u + u²."""
    identity = read_csv_rows(results / "a3/identity_bound.csv")
    fp32 = read_csv_rows(results / "a3/fp32_dequant_bound.csv")
    rows = []
    for source in dict.fromkeys(r["source"] for r in identity):
        subset = [r for r in identity if r["source"] == source]
        rows.append((f"Đồng nhất SSE, {source}", len(subset), "γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r))",
                     f'{max(float(r["residual_over_bound"]) for r in subset):.2g}', "0"))
    rows.append(("Khôi phục FP32 so với FP64, 21 khối", len(fp32), "(2u₃₂ + u₃₂²)·abs(ŵ)",
                 f'{max(float(r["max_diff_over_bound"]) for r in fp32):.2g}',
                 f'{sum(int(r["violations"]) for r in fp32)} (ΔMSE tương đối ≤ '
                 f'{max(float(r["mse_relative_change"]) for r in fp32):.1g})'))
    return table("Cận sai số làm tròn của chính phép đo", "a3/identity_bound.csv",
                 ("Kiểm tra", "Số hàng", "Cận", "max (sai lệch / cận)", "Vi phạm"), rows) + (
        " · [fp32_dequant_bound.csv](../results/a3/fp32_dequant_bound.csv)")


def memory_table(results: Path) -> str:
    """Theoretical bytes per weight next to the tracemalloc slope, plus the N where L2/L3 overflow."""
    cache = read_csv_rows(results / "tv3/report_run/cache_levels.csv")
    timing = read_csv_rows(results / "tv3/report_run/complexity_summary.csv")
    rows = []
    for r in read_csv_rows(results / "tv3/report_run/memory_constant.csv"):
        key = (r["method"], r["phase"])
        levels = {c["level"]: float(c["crossing_n"]) for c in cache if (c["method"], c["phase"]) == key}
        ns = [(int(s["size"]), float(s["ns_per_element"])) for s in timing if (s["method"], s["phase"]) == key]
        # median ns/weight with the working set inside L2 versus beyond L3: a cache step would show a ratio > 1
        inside = [v for n, v in ns if n < levels.get("L2", 0)]
        beyond = [v for n, v in ns if n > levels.get("L3", float("inf"))]
        step = f"{np.median(inside):.3g} / {np.median(beyond):.3g}" if inside and beyond else "—"
        rows.append((r["method"], r["phase"], f'{float(r["theory_bytes_per_weight"]):.2f}',
                     f'{float(r["measured_bytes_per_weight"]):.2f}', f'{float(r["relative_gap"]):+.1%}',
                     " / ".join(f"{levels[k]:,.0f}" for k in ("L2", "L3") if k in levels) or "—", step))
    return table("Hằng số bộ nhớ c (byte/trọng số): lý thuyết và đo tracemalloc; mốc bộ đệm", "tv3/report_run/memory_constant.csv",
                 ("Phương án", "Pha", "c lý thuyết", "c đo", "Lệch", "N vượt L2 / L3", "ns/trọng số trong L2 / ngoài L3"),
                 rows) + " · [cache_levels.csv](../results/tv3/report_run/cache_levels.csv)"


def matmul_table(results: Path) -> str:
    """y = W·X for one projection shape per stored format (CPU, 16 tokens)."""
    cost = read_csv_rows(results / "tv3/report_run/matmul_cost.csv")
    largest = max(int(r["out_features"]) * int(r["in_features"]) for r in cost)
    rows = [(r["format"], f'{int(r["stored_bytes"]) / 2**20:.1f}',
             f'{1e3 * float(r["median_seconds"]):.3g}', f'{float(r["time_over_float32"]):.3g}',
             f'{float(r["relative_output_error"]):.2g}')
            for r in cost if int(r["out_features"]) * int(r["in_features"]) == largest]
    shape = next(f'{r["out_features"]}×{r["in_features"]}' for r in cost
                 if int(r["out_features"]) * int(r["in_features"]) == largest)
    return table(f"Nhân ma trận y = W·X, W {shape}, theo định dạng lưu (CPU, 16 token; shape nhỏ hơn: xem CSV)",
                 "tv3/report_run/matmul_cost.csv", ("Định dạng", "MiB lưu", "ms", "× FP32", "Sai số tương đối của y"), rows)


def coverage_table(results: Path) -> str:
    """Plasmode coverage of the paired document bootstrap, real (ΔL_i, n_i) resampled with a known truth."""
    names = {"gaussian": "Gauss tổng hợp", "independent": "Plasmode độc lập", "clustered": "Plasmode cụm"}
    rows = [(names.get(r["scenario"], r["scenario"]), r["documents"], r["cluster_size"],
             f'{float(r["coverage"]):.1%}', f'[{float(r["wilson_low"]):.1%}; {float(r["wilson_high"]):.1%}]')
            for r in read_csv_rows(results / "tv3/coverage.csv")
            if r["scenario"] != "gaussian" or r["documents"] in ("8", "62")]
    return table("Độ phủ thực của CI 95% bootstrap tài liệu", "tv3/coverage.csv",
                 ("Kịch bản", "Số tài liệu", "Cỡ cụm m", "Độ phủ", "Wilson 95%"), rows)


def group_grid_table(results: Path) -> str:
    """Symmetric vs asymmetric Group-G on real contiguous groups (median over 21 blocks)."""
    rows = [(f'INT{r["bits"]}', r["group_size"], f'{float(r["sym_bits_per_weight"]):.3g} / {float(r["asym_bits_per_weight"]):.3g}',
             f'{float(r["median_sym_mse_over_var"]):.3g}', f'{float(r["median_asym_mse_over_var"]):.3g}',
             f'{float(r["median_asym_over_sym"]):.3f}', f'{float(r["asym_better_share"]):.0%}')
            for r in read_csv_rows(results / "a3/blocks_group_grid_summary.csv") if r["bits"] == "4"]
    return table("Cỡ nhóm G trên khối liền kề, INT4: đối xứng và bất đối xứng (trung vị 21 khối; INT8: xem CSV)",
                 "a3/blocks_group_grid_summary.csv",
                 ("Bit", "G", "Bit/trọng số sym / asym", "MSE/σ² sym", "MSE/σ² asym", "Asym/Sym", "Khối Asym tốt hơn"), rows)


VERDICT = {"correct": "Đúng", "wrong": "**Sai**", "untested": "Chưa kiểm được", "insufficient": "Chưa đủ mẫu", "unstable": "Không ổn định"}
OWNER = {f"ThanhVien{i}": f"TV{i}" for i in range(1, 5)}


def predictions_table(results: Path) -> str:
    """E4-E17 of report/du_doan_E4_E17.md: prediction, measurement and verdict, from the verdict CSVs."""
    rows = []
    for path in (results / "a3/holdout/holdout_verdicts.csv", results / "tv3/report_run/timing_verdicts.csv"):
        if path.exists():
            rows += read_csv_rows(path)
    order = ["E4", "E8", "E9", "E14", "E15", "E16", "E17", "E5", "E6", "E7", "E10", "E11", "E12", "E13"]
    rows.sort(key=lambda r: order.index(r["experiment"]))
    # A timing verdict that changes between saved runs is inconclusive, whatever the submitted run said.
    runs = results / "tv3/report_run/timing_verdicts_all_runs.csv"
    seen: dict[str, set] = {}
    for r in read_csv_rows(runs) if runs.exists() else []:
        seen.setdefault(r["experiment"], set()).add(r["verdict"])
    body = [(f'{r["experiment"]} ({", ".join(OWNER.get(o.strip(), o.strip()) for o in r["owner"].split(","))})',
             r["prediction"], r["measured"].replace("|", "/"),
             "Không kết luận" if len(seen.get(r["experiment"], ())) > 1 else VERDICT[r["verdict"]])
            for r in rows if r["verdict"] != "correct" or len(seen.get(r["experiment"], ())) > 1]
    return table("Các dự đoán E4–E17 không đúng (du_doan_E4_E17.md)", "a3/holdout/holdout_verdicts.csv",
                 ("Mã (người dự đoán)", "Dự đoán", "Đo được", "Kết quả"), body)


def write_report_tables(results: Path) -> None:
    blocks = study_tables(results) | {
        "sources": sources_table(results),
        "tiles": tiles_table(results),
        "tile_methods": tile_methods_table(results),
        "sinq_reversal": sinq_reversal_table(results),
        "sinq_traits": sinq_traits_table(results),
        "sinq_verdicts": sinq_verdicts_table(results),
        "complexity": complexity_table(results),
        "decision": decision_table(results),
        "sinq_output": sinq_output_table(results),
        "traits": traits_table(results),
        "dequant": dequant_table(results),
        "k_rule": k_rule_table(results),
        "signal": signal_table(results),
        "bounds": bounds_table(results),
        "memory": memory_table(results),
        "matmul": matmul_table(results),
        "coverage": coverage_table(results),
        "group_grid": group_grid_table(results),
        "predictions": predictions_table(results),
        "switch": switch_table(results),
        "threshold_curve": threshold_curve_table(results),
        "mechanism": mechanism_table(results),
        "week8": week8_table(results),
        "p999_verdicts": p999_verdicts_table(results),
    } | gpu_tables(results)
    body = "\n\n".join(f"<!-- {key} -->\n{content}" for key, content in blocks.items())
    atomic_write_text(results / "bang_bao_cao.md", "# Bảng số liệu dùng trong báo cáo\n\n" + body + "\n")

