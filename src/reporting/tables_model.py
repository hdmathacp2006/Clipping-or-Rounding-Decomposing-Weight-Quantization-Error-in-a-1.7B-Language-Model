"""Các bảng đo trên mô hình: sai số đầu ra, ngưỡng, cơ chế P99,9 và từng nguồn sai số."""
from __future__ import annotations

from pathlib import Path

from src.core.io import read_csv_rows
from src.reporting.table_format import short, table, vn


def sinq_output_table(results: Path) -> str:
    """Sai số đầu ra của SINQ128 so với Group128Asym trên đầu vào thật của mọi ma trận."""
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


def threshold_curve_table(results: Path) -> str:
    """Giá của từng ngưỡng Group128 INT4 trên mô hình: MSE và ΔNLL chọn hai ngưỡng khác nhau."""
    curve = sorted((r for r in read_csv_rows(results / "a3/mechanism_variants.csv") if r["kind"] == "full"),
                   key=lambda r: float(r["variant"][1:].removesuffix("_full")))
    rows = [(r["variant"].removesuffix("_full").upper().replace(".", ","), vn(1e5 * float(r["mse"]), ".3f"), vn(r["ppl"], ".2f"),
             f'{vn(r["dnll"], ".4f")} [{vn(r["dnll_low"], ".4f")}; {vn(r["dnll_high"], ".4f")}]') for r in curve]
    return table("Group128 INT4 theo ngưỡng trên toàn mô hình (GPU, 62 tài liệu, CI 95% ghép cặp)", "a3/mechanism_variants.csv",
                 ("Ngưỡng", "MSE trọng số (×10⁻⁵)", "PPL", "ΔNLL/token so với FP32"), rows)


def mechanism_table(results: Path) -> str:
    """Khoảng hại G giữa P99,9 và P100 đến từ đâu: đối chứng, phép chiếu và từng tầng."""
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


def gpu_tables(results: Path) -> dict[str, str]:
    """Bảng PPL của các cấu hình và các phép so ghép cặp."""
    folders = sorted(results.glob("matrix/*/full/format_comparison.csv"))
    if not folders:
        return {}
    path = folders[-1]
    ci_path = path.with_name("paired_ci.csv")
    model = table("Chất lượng và chi phí lưu trữ cấp mô hình", path.relative_to(results).as_posix(),
                  ("Cấu hình", "PPL", "MSE cắt", "MSE tròn", "Phần cắt / MSE", "Trọng số bị cắt",
                   "Byte trọng số", "Forward (s)"),
                  ((r["method"], f'{float(r["ppl"]):.5g}', short(r["mse_clip"]), short(r["mse_round"]),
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
    """Tác hại đo trực tiếp của riêng cắt và riêng làm tròn (GPU, CI ghép cặp theo tài liệu)."""
    harm = {r["variant"]: r for r in read_csv_rows(results / "a3/source_harm.csv")}
    contrasts = {r["contrast"]: r for r in read_csv_rows(results / "a3/source_contrasts.csv")}

    def dnll(key: str) -> str:
        """ΔNLL kèm CI của một biến thể, đã định dạng."""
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
