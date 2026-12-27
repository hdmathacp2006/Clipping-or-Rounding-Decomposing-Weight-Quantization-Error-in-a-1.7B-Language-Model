"""Các bảng đo trên trọng số: ngưỡng tối ưu, SINQ, điểm đổi của zero-point, cỡ nhóm và cận làm tròn."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.io import read_csv_rows
from src.reporting.table_format import NAMES, pct, short, table, vn


def tiles_table(results: Path) -> str:
    """Kết quả chính: phân vị tối ưu của bốn phương án trên 21 mảnh đủ hàng."""
    ci = lambda r, low, high: f"[{pct(r[low])}; {pct(r[high])}]"
    rows = [(f'{NAMES[r["method"]]} INT{r["bits"]}', pct(r["median_p"]), ci(r, "ci_low", "ci_high"), ci(r, "layer_ci_low", "layer_ci_high"),
             f'{pct(r["min_p"])} – {pct(r["max_p"])}', f'{vn(100 * float(r["median_round_share"]), ".1f")}%',
             f'{vn(100 * float(r["median_gain_over_p100"]), ".2f")}%') for r in read_csv_rows(results / "a3/tiles_summary.csv")]
    return table("Ngưỡng tối ưu p* trên 21 mảnh đủ hàng (3 lớp × 7 phép chiếu)", "a3/tiles_summary.csv",
                 ("Phương án", "Trung vị p*", "CI 95% (lấy lại mảnh)", "CI 95% (lấy lại lớp)", "Khoảng p*", "Phần tròn tại p*",
                  "MSE giảm so với P100"), rows)


def tile_methods_table(results: Path) -> str:
    """MSE ở P100 của SINQ128 so với Group128Asym trên cả hai bộ mảnh."""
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
    """Thí nghiệm nghịch: mỗi lần đổi một đặc tính của mảnh tổng hợp, 30 seed ghép cặp."""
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
    """Đặc tính nào của mảnh thật đi cùng MSE thấp hơn của SINQ128? (thăm dò)"""
    names = {"extreme_share": "Phần cực trị hàng nằm ở 8 cột σ lớn nhất", "column_ratio": "σ cột lớn nhất / nhỏ nhất",
             "imbalance_before": "Mất cân bằng I trước khi chạy", "predicted_sinq_over_asym": "Công thức ρ"}
    data = {(r["trait"], r["tile_set"]): r for r in read_csv_rows(results / "a3/sinq_traits.csv")}
    rows = [(label, *(vn(data[trait, s]["spearman"], ".2f") for s in ("tiles", "tiles_holdout")),
             f'{vn(data[trait, "both"]["spearman"], ".2f")} [{vn(data[trait, "both"]["ci_low"], ".2f")}; {vn(data[trait, "both"]["ci_high"], ".2f")}]')
            for trait, label in names.items()]
    return table("Tương quan Spearman với MSE SINQ128/Asym, INT4 (khảo sát, chọn đặc tính sau khi thấy số)", "a3/sinq_traits.csv",
                 ("Đặc tính của mảnh", "21 mảnh lớp 0, 13, 27", "21 mảnh giữ lại", "Cả 42, CI 95%"), rows)


def switch_table(results: Path) -> str:
    """Tỉ số MSE bất đối xứng/đối xứng khi ép độ lệch tâm về d, cạnh công thức theo bước."""
    data = {(r["bits"], float(r["off_centre"])): r for r in read_csv_rows(results / "a3/switch_summary.csv")}
    rows = [(vn(d, "g"), *(cell for bits in ("4", "8") for r in [data[bits, d]] for cell in (
        vn(r["predicted"], ".3f"), f'{vn(r["median_ratio"], ".3f")} [{vn(r["min_ratio"], ".3f")}; {vn(r["max_ratio"], ".3f")}]',
        f'{r["blocks_paying_back"]}/21'))) for d in (0.0, 0.02, 0.04, 0.05, 0.1)]
    return table("Thí nghiệm nghịch: MSE Asym/đối xứng khi ép độ lệch tâm d trên nhóm thật (trung vị [min; max] 21 khối)",
                 "a3/switch_summary.csv", ("d", "INT4 dự báo", "INT4 đo", "Đáng thêm bit", "INT8 dự báo", "INT8 đo", "Đáng thêm bit"), rows)


def traits_table(results: Path) -> str:
    """Mẫu ``k_proj`` và 196 ma trận Qwen nằm ở đâu trên các trục của bảng quyết định."""
    rows = [(f'fixture {r["tensor"]}', f'{float(r["max_abs_over_sigma"]):.3g}', f'{float(r["pG_ge_4sigma"]):.3g}', "—")
            for r in read_csv_rows(results / "a3/fixture_traits.csv")]
    qwen = [r for r in read_csv_rows(results / "a3/tensor_decision.csv") if r["bits"] == "4"]
    spread = lambda key: "/".join(f"{q:.3g}" for q in np.quantile([float(r[key]) for r in qwen], [0.1, 0.5, 0.9]))
    rows.append((f"Qwen, {len(qwen)} tensor đầy đủ (P10/P50/P90)", *map(spread, ("max_abs_over_sigma", "pG_ge_4sigma", "off_centre"))))
    return table("Đặc tính đo được của tensor thật", "a3/tensor_decision.csv",
                 ("Tensor", "max abs(w)/σ", "pG (abs(w) ≥ 4σ)", "Độ lệch tâm d"), rows) + (
        " · [fixture_traits.csv](../results/a3/fixture_traits.csv)")


def study_tables(results: Path) -> dict[str, str]:
    """Các bảng của những thí nghiệm trên 21 khối, theo tên."""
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
                         ((r["method"], r["case"], short(r["mse_clip"]), short(r["mse_round"]), short(r["mse_total"]),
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


def k_rule_table(results: Path) -> str:
    """Ngưỡng làm nhỏ nhất ``k·MSE_clip + MSE_round + MSE_cross``, với k đo trên GPU."""
    names = {"mse_min": "k = 1 (cực tiểu MSE)", "k_low": "k cận dưới CI", "k_point": "k điểm", "k_high": "k cận trên CI"}
    rows = [(f'{r["source"]} INT{r["bits"]}', names[r["k_choice"]], f'{float(r["k"]):.3g}', pct(r["median_p"]),
             f'{pct(r["min_p"])} – {pct(r["max_p"])}', f'{float(r["share_p100"]):.0%}',
             f'{float(r["superadditive_dnll"]):+.3f}')
            for r in read_csv_rows(results / "a3/k_rule.csv") if r["k_choice"] in ("mse_min", "k_point")]
    return table("Quy tắc k: cực tiểu k·MSE cắt + MSE tròn + MSE chéo trên 21 khối (hai đầu CI của k: xem CSV)", "a3/k_rule.csv",
                 ("Nguồn k", "Lựa chọn", "k", "Trung vị p*_k", "Khoảng", "p*_k = P100", "ΔNLL siêu cộng tính"), rows)


def signal_table(results: Path) -> str:
    """Tương quan của từng nguồn sai số với tín hiệu ``W·x`` và mức cộng dồn trong một tầng."""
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
    """Kiểm dấu phẩy động: phần dư của đồng nhất thức và sai số khôi phục FP32 so với cận."""
    identity = read_csv_rows(results / "a3/identity_bound.csv")
    fp32 = read_csv_rows(results / "a3/fp32_dequant_bound.csv")
    rows = []
    for source in dict.fromkeys(r["source"] for r in identity):
        subset = [r for r in identity if r["source"] == source]
        rows.append((f"Đồng nhất SSE, {source}", len(subset), "γ_(n+10)·(SSE + SSE_c + SSE_r + 2√(SSE_c·SSE_r))",
                     f'{max(float(r["residual_over_bound"]) for r in subset):.2g}', "0"))
    tiles = read_csv_rows(results / "a3/tiles_identity_bound.csv")
    rows.append(("Đồng nhất SSE, 21 mảnh, đủ bốn phương án", sum(int(r["measurements"]) for r in tiles),
                 "như trên; SINQ128 thêm 4u·√MSE·(rms(W) + √MSE)",
                 f'{max(float(r["max_residual_over_bound"]) for r in tiles):.2g}', str(sum(int(r["violations"]) for r in tiles))))
    for label, bound, subset in (
            ("ba phương án không có scale cột, 21 khối", "(2u₃₂ + u₃₂²)·abs(ŵ)", [r for r in fp32 if r["granularity"] != "sinq"]),
            ("SINQ128, 21 mảnh", "((1 + u₃₂)⁴ − 1)·abs(ŵ)", [r for r in fp32 if r["granularity"] == "sinq"])):
        rows.append((f"Khôi phục FP32 so với FP64, {label}", len(subset), bound,
                     f'{max(float(r["max_diff_over_bound"]) for r in subset):.2g}',
                     f'{sum(int(r["violations"]) for r in subset)} (ΔMSE tương đối ≤ '
                     f'{max(float(r["mse_relative_change"]) for r in subset):.1g})'))
    return table("Cận sai số làm tròn của chính phép đo", "a3/identity_bound.csv",
                 ("Kiểm tra", "Số hàng", "Cận", "max (sai lệch / cận)", "Vi phạm"), rows) + (
        " · [tiles_identity_bound.csv](../results/a3/tiles_identity_bound.csv)"
        " · [fp32_dequant_bound.csv](../results/a3/fp32_dequant_bound.csv)")


def group_grid_table(results: Path) -> str:
    """Lưới đối xứng và bất đối xứng theo cỡ nhóm (trung vị 21 khối)."""
    rows = [(f'INT{r["bits"]}', r["group_size"], f'{float(r["sym_bits_per_weight"]):.3g} / {float(r["asym_bits_per_weight"]):.3g}',
             f'{float(r["median_sym_mse_over_var"]):.3g}', f'{float(r["median_asym_mse_over_var"]):.3g}',
             f'{float(r["median_asym_over_sym"]):.3f}', f'{float(r["asym_better_share"]):.0%}')
            for r in read_csv_rows(results / "a3/blocks_group_grid_summary.csv") if r["bits"] == "4"]
    return table("Cỡ nhóm G trên khối liền kề, INT4: đối xứng và bất đối xứng (trung vị 21 khối; INT8: xem CSV)",
                 "a3/blocks_group_grid_summary.csv",
                 ("Bit", "G", "Bit/trọng số sym / asym", "MSE/σ² sym", "MSE/σ² asym", "Asym/Sym", "Khối Asym tốt hơn"), rows)
