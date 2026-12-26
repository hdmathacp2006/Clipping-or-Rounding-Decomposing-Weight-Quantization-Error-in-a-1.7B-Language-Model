"""Dữ liệu của các biểu đồ thay cho bảng số trong ``report/bao_cao.tex``: mỗi hàm trả về ``{tên tệp .dat: nội dung}``.

Mỗi điểm vẽ là một ô của tệp trong ``results/``; riêng độ phủ lý thuyết của tài liệu theo cụm là công thức ở mục 7 của báo cáo.
"""
from __future__ import annotations

from pathlib import Path
from statistics import NormalDist

from src.core.io import read_csv_rows
from src.reporting.latex_format import METHODS, number

PROJECTION_ORDER = ("all", "v_proj", "q_proj", "up_proj", "down_proj", "k_proj", "o_proj", "gate_proj")
GROUPED = ("group128_quant", "group128_asym", "sinq128")
FORMAT_ORDER = ("fp32", "fp16", "bf16", "int8_group128_quant", "int4_group128_quant", "int4_group128_asym", "int4_sinq128")


def data_file(header: tuple[str, ...], rows) -> str:
    """Tệp dữ liệu cách nhau bằng khoảng trắng cho pgfplots."""
    return "\n".join([" ".join(header), *(" ".join(str(v) for v in row) for row in rows)]) + "\n"


def _spread(row: dict, value: str, low: str, high: str) -> tuple[float, float, float]:
    """Giá trị và hai đoạn của thanh sai số."""
    middle = float(row[value])
    return middle, middle - float(row[low]), float(row[high]) - middle


def projections(results: Path) -> dict[str, str]:
    """Ba phần của mức đổi sai số đầu ra (SINQ128 so với Group128Asym), theo projection."""
    data = {r["projection"]: r for r in read_csv_rows(results / "a3/limits_split_summary.csv") if r["method"] == "sinq128"}
    return {"phep_chieu": data_file(("y", "size", "place", "correlation"), [
        (y, *(data[name][f"median_d_{part}"] for part in ("size", "place", "correlation"))) for y, name in enumerate(PROJECTION_ORDER)])}


def sources(results: Path) -> dict[str, str]:
    """Tỉ số k_clip / k_round kèm CI; bỏ dòng không xác định được tỉ số."""
    data = {(r["bits"], r["method"]): r for r in read_csv_rows(results / "a3/four_sources.csv")}
    return {f"tach_nguon_{bits}": data_file(("y", "ratio", "minus", "plus", "label"), [
        (y, *_spread(data[bits, m], "ratio", "ratio_low", "ratio_high"), number(data[bits, m]["ratio"], ".1f")) for y, m in enumerate(METHODS) if data[bits, m]["ratio"]])
        for bits in ("4", "8")}


def second_order(results: Path) -> dict[str, str]:
    """ΔNLL dự báo từ khai triển bậc hai theo ΔNLL đo được, mỗi phương án một tệp."""
    rows = [r for r in read_csv_rows(results / "a3/sensitivity_variants.csv") if r["source"] == "full"]
    short = {"group128": "group128_quant", "asym128": "group128_asym", "sinq128": "sinq128"}
    return {f"bac_hai_{method}": data_file(("measured", "predicted", "minus", "plus"), [
        (r["measured"], *_spread(r, "predicted", "predicted_low", "predicted_high")) for r in rows if r["label"].split("_p")[0] == name])
        for name, method in short.items()}


def grids(results: Path) -> dict[str, str]:
    """ΔNLL của lưới gốc, của từng lưới lặp, và trung bình ± SD của tám lưới."""
    rows, found = read_csv_rows(results / "a3/four_grids.csv"), {}
    noise = {(r["bits"], r["method"]): r for r in read_csv_rows(results / "a3/four_grid_noise.csv")}
    for bits in ("4", "8"):
        chosen = [(GROUPED.index(r["method"]), r) for r in rows if r["bits"] == bits and r["method"] in GROUPED]
        found[f"luoi_{bits}_goc"] = data_file(("y", "dnll"), [(y, r["dnll"]) for y, r in chosen if r["grid"] == "base"])
        found[f"luoi_{bits}_lap"] = data_file(("y", "dnll"), [(y, r["dnll"]) for y, r in chosen if r["grid"] != "base"])
        summary = [(y, noise[bits, m]) for y, m in enumerate(GROUPED)]
        found[f"luoi_{bits}_tb"] = data_file(("y", "dnll", "label"), [
            (y, r["mean"], f'{number(r["mean"], ".4f")}~±~{number(r["sd"], ".4f")}') for y, r in summary])
    return found


def slopes(results: Path) -> dict[str, str]:
    """Slope log–log của phase quantization: lượt chính kèm CI, ba lượt lặp, và phép chép mảng làm mốc."""
    main = {r["method"]: r for r in read_csv_rows(results / "tv3/large/beyond_l3_slopes.csv") if r["phase"] == "quantize"}
    copied = next(r for r in read_csv_rows(results / "tv3/report_run/copy_slopes.csv") if r["kind"] == "fresh")
    again = read_csv_rows(results / "tv3/repeats/repeat_summary.csv")
    order, header = list(METHODS), ("y", "slope", "minus", "plus")
    return {"slope_chinh": data_file(header, [(y, *_spread(main[m], "slope", "ci_low", "ci_high")) for y, m in enumerate(order)]),
            "slope_lap": data_file(("y", "slope"), [(order.index(r["method"]), r["slope"]) for r in again]),
            "slope_chep": data_file(header, [(len(order), *_spread(copied, "slope", "ci_low", "ci_high"))])}


def group_sizes(results: Path) -> dict[str, str]:
    """MSE/σ² theo số bit cho mỗi weight khi đổi group size, lưới đối xứng và bất đối xứng."""
    rows = read_csv_rows(results / "a3/blocks_group_grid_summary.csv")
    return {f"nhom_{bits}_{grid}": data_file(("bpw", "mse", "group"), [
        (r[f"{grid}_bits_per_weight"], r[f"median_{grid}_mse_over_var"], r["group_size"]) for r in rows if r["bits"] == bits])
        for bits in ("4", "8") for grid in ("sym", "asym")}


def speeds(results: Path) -> dict[str, str]:
    """Khoảng tỉ số thời gian cả mô hình so với BF16 qua các lượt, khi đọc prompt và khi sinh token."""
    data = {(r["task"], r["model"]): r for r in read_csv_rows(results / "a3/format_repeats.csv")}
    return {f"toc_do_{task}": data_file(("y", "low", "high"), [
        (y, data[task, name]["lowest_ratio"], data[task, name]["highest_ratio"]) for y, name in enumerate(FORMAT_ORDER) if name != "bf16"])
        for task in ("prefill", "decode")}


def coverage(results: Path) -> dict[str, str]:
    """Độ phủ (%) của CI theo số tài liệu, kèm CI Wilson; với tài liệu theo cụm thì thêm giá trị lý thuyết."""
    rows, normal = read_csv_rows(results / "tv3/coverage.csv"), NormalDist()
    percent = lambda r: tuple(100 * v for v in _spread(r, "coverage", "wilson_low", "wilson_high"))
    header = ("m", "c", "minus", "plus")
    found = {f"do_phu_{name}": data_file(header, [(r["documents"], *percent(r)) for r in rows if r["scenario"] == name])
             for name in ("gaussian", "independent", "clustered")}
    theory = lambda size: 100 * (2 * normal.cdf(normal.inv_cdf(0.975) / size ** 0.5) - 1)
    found["do_phu_ly_thuyet"] = data_file(("m", "c"), [(r["documents"], theory(int(r["cluster_size"]))) for r in rows if r["scenario"] == "clustered"])
    return found


def outliers(results: Path) -> dict[str, str]:
    """Mức giảm MSE (%) của Group128 so với MinMax theo tỉ lệ (%) group có ngoại lai 8σ, kèm CI, và mức hòa vốn."""
    rows = [r for r in read_csv_rows(results / "a3/outlier_reversal_summary.csv")
            if (r["severity"], r["group_size"], r["method"]) == ("8", "128", "group128_quant")]
    return {"nghich_outlier": data_file(("groups", "saved", "minus", "plus", "even"), [
        (100 * float(r["groups_hit"]), *(100 * v for v in _spread(r, "saved_share", "saved_low", "saved_high")),
         100 * float(r["break_even_share"])) for r in rows])}


def chart_data(results: Path) -> dict[str, str]:
    """Gộp dữ liệu của mọi biểu đồ trong tệp này."""
    found: dict[str, str] = {}
    for build in (projections, sources, second_order, grids, slopes, group_sizes, speeds, coverage, outliers):
        found.update(build(results))
    return found
