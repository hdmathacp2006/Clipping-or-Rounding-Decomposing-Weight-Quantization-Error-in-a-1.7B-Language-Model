"""Các bảng chi phí: thời gian, bộ nhớ, giải lượng tử, nhân ma trận và độ phủ CI."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.io import read_csv_rows
from src.experiments.timing_replay import TIMING_REPORT
from src.reporting.table_format import table, vn


def dequant_table(results: Path) -> str:
    """Chi phí khôi phục FP32 theo định dạng: độ dốc, ns mỗi trọng số và thông lượng ở N lớn nhất."""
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


def complexity_table(results: Path) -> str:
    """Mỗi phương án và pha một dòng: bậc thời gian, độ dốc có CI, hằng số bộ nhớ c và bước nhảy cache."""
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
        # trung vị ns mỗi trọng số khi vượt L3 chia khi còn trong L2: có bước nhảy cache thì tỉ số > 1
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


def memory_table(results: Path) -> str:
    """Số byte mỗi trọng số theo lý thuyết cạnh số đo, và N mà dữ liệu vượt L2, L3."""
    cache = read_csv_rows(results / "tv3/report_run/cache_levels.csv")
    timing = read_csv_rows(results / "tv3/report_run/complexity_summary.csv")
    rows = []
    for r in read_csv_rows(results / "tv3/report_run/memory_constant.csv"):
        key = (r["method"], r["phase"])
        levels = {c["level"]: float(c["crossing_n"]) for c in cache if (c["method"], c["phase"]) == key}
        ns = [(int(s["size"]), float(s["ns_per_element"])) for s in timing if (s["method"], s["phase"]) == key]
        # trung vị ns mỗi trọng số khi vượt L3 chia khi còn trong L2: có bước nhảy cache thì tỉ số > 1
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
    """``y = W·X`` của một phép chiếu theo định dạng lưu (CPU, 16 token)."""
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
    """Độ phủ của CI bootstrap theo tài liệu, bốc từ số thật ``(ΔL_i, n_i)``."""
    names = {"gaussian": "Gauss tổng hợp", "independent": "Plasmode độc lập", "clustered": "Plasmode cụm"}
    rows = [(names.get(r["scenario"], r["scenario"]), r["documents"], r["cluster_size"],
             f'{float(r["coverage"]):.1%}', f'[{float(r["wilson_low"]):.1%}; {float(r["wilson_high"]):.1%}]')
            for r in read_csv_rows(results / "tv3/coverage.csv")
            if r["scenario"] != "gaussian" or r["documents"] in ("8", "62")]
    return table("Độ phủ thực của CI 95% bootstrap tài liệu", "tv3/coverage.csv",
                 ("Kịch bản", "Số tài liệu", "Cỡ cụm m", "Độ phủ", "Wilson 95%"), rows)


def copy_model_table(results: Path) -> str:
    """Sai số khi dự đoán hai N lớn nhất từ chi phí chép mảng, đặt cạnh sai số khi coi ns mỗi trọng số không đổi."""
    rows = [(r["machine"], r["method"], vn(r["slope"], ".2f"), vn(r["fixed_ns"], ".1f"), vn(r["copies"], ".1f"),
             f'{vn(100 * float(r["model_error"]), ".0f")}%', f'{vn(100 * float(r["constant_error"]), ".0f")}%')
            for r in read_csv_rows(results / "tv3/copy_model.csv")]
    return table("Độ dốc thời gian lệch khỏi 1 vì bộ nhớ: ns(N) = a + k·c(N), kiểm trên hai N lớn nhất", "tv3/copy_model.csv",
                 ("Máy", "Phương án", "Độ dốc", "a (ns)", "k", "Sai số của mô hình", "Sai số khi coi ns không đổi"), rows)


def interval_table(results: Path) -> str:
    """Hai loại CI qua các lưới lặp, sai số chuẩn của từng nguồn và độ phủ của mỗi loại."""
    ends = lambda r, kind: f'[{vn(r[f"{kind}_low"], ".4f")}; {vn(r[f"{kind}_high"], ".4f")}] ({vn(100 * float(r[f"{kind}_coverage"]), ".1f")}%)'
    rows = [(f'INT{r["bits"]}', f'{r["first"]} − {r["second"]}', vn(r["mean"], ".4f"), vn(r["se_grid"], ".5f"), vn(r["se_document"], ".5f"),
             ends(r, "both"), ends(r, "wide")) for r in read_csv_rows(results / "a3/two_sources.csv")]
    return table("ΔNLL trung bình qua 8 lưới: hai nguồn dao động và độ phủ của CI", "a3/two_sources.csv",
                 ("Bit", "Cặp", "Hiệu", "SE do lưới", "SE do tài liệu", "CI bốc lại cả hai (độ phủ)", "CI Student (độ phủ)"), rows)
