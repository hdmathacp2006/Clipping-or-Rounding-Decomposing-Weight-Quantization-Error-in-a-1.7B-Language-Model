"""Bảng và dữ liệu hình LaTeX của lượt đo bù: bốn phương án ở cùng ngưỡng, cùng phép tách nguồn, cùng tám lưới; năm định dạng chạy thật."""
from __future__ import annotations

from pathlib import Path

from src.core.io import read_csv_rows
from src.reporting.latex_format import METHODS, SPACE, interval, number, percentile

FORMATS = {"fp32": ("FP32", "fp32"), "fp16": ("FP16", "fp16"), "bf16": ("BF16", "bf16"), "int8_group128_quant": ("INT8 Group128", "int8"),
           "int4_group128_quant": ("INT4 Group128", "int4"), "int4_group128_asym": ("INT4 Group128Asym", "group128_asym"),
           "int4_sinq128": ("INT4 SINQ128", "sinq128")}


def _digits(value: str) -> str:
    """ΔNLL từ 1 trở lên chỉ cần hai chữ số thập phân."""
    return ".4f" if abs(float(value)) < 1 else ".2f"


def _spaced(rows_of) -> list:
    """Ghép hai khối INT4 và INT8, có khoảng cách ở giữa."""
    return [*rows_of("4"), SPACE, *rows_of("8")]


def sources(results: Path) -> list:
    """Tác hại của riêng cắt và riêng làm tròn ở P99,75."""
    data = {(r["bits"], r["method"]): r for r in read_csv_rows(results / "a3/four_sources.csv")}

    def row(bits: str, method: str) -> tuple:
        """Một phương án ở một mức bit."""
        r = data[bits, method]
        cell = lambda name: f'{number(r[f"dnll_{name}"], _digits(r[f"dnll_{name}"]))} {interval(r, (f"{name}_low", f"{name}_high"), _digits(r[f"dnll_{name}"]))}'
        return f"INT{bits} {METHODS[method]}", cell("clip"), cell("round")

    return _spaced(lambda bits: [row(bits, m) for m in METHODS])


def model_thresholds(results: Path) -> list:
    """Ngưỡng có MSE thấp nhất và ngưỡng có ΔNLL thấp nhất trong các mức đã chấm trên mô hình."""
    data = read_csv_rows(results / "a3/four_thresholds.csv")

    def row(bits: str, method: str) -> tuple:
        """Một phương án ở một mức bit."""
        chosen = [r for r in data if (r["bits"], r["method"]) == (bits, method)]
        whole, mse, model = (next(r for r in chosen if test(r)) for test in (
            lambda r: float(r["percentile"]) == 1, lambda r: r["best_mse"] == "1", lambda r: r["best_model"] == "1"))
        cell = lambda r: (percentile(r["percentile"]), number(r["dnll"], _digits(r["dnll"])))
        return (f"INT{bits} {METHODS[method]}", str(len(chosen)), number(whole["dnll"], _digits(whole["dnll"])), *cell(mse), *cell(model),
                f'{number(model["gap"], _digits(model["gap"]))} {interval(model, ("gap_low", "gap_high"), _digits(model["gap"]))}'
                if model is not whole else "0")

    return _spaced(lambda bits: [row(bits, m) for m in METHODS])


def formats(results: Path) -> list:
    """Các định dạng chạy thật: bộ nhớ, chất lượng và thời gian một phép nhân."""
    here = {r["model"]: r for r in read_csv_rows(results / "a3/format_quality.csv")}
    kernel = {r["model"]: r for r in read_csv_rows(results / "a3/kernel_quality.csv")}
    speed = {(r["task"], r["model"]): r for r in read_csv_rows(results / "a3/format_repeats.csv")}
    rows = []
    for name, (label, short) in FORMATS.items():
        r = here.get(short) or kernel[short]
        micro = lambda tokens: 1e6 * float(speed[f"matmul_{tokens}", name]["median_seconds"])
        rows.append((label, number(float(r["held_bytes"]) / 1e9, ".2f"), number(r["ppl"], ".3f"), number(r["dnll"], ".4f"),
                     number(micro(1), ".1f"), number(micro(256), ".0f")))
    return rows


def curves(results: Path) -> dict[str, list[tuple]]:
    """Dữ liệu hình: MSE và ΔNLL theo ngưỡng của từng phương án ở INT4; hoành độ là số thứ tự của ngưỡng."""
    levels = (0.98, 0.9895, 0.99, 0.995, 0.9975, 0.999, 0.9995, 0.9999, 1.0)
    found: dict[str, list[tuple]] = {}
    for r in read_csv_rows(results / "a3/four_thresholds.csv"):
        if r["bits"] == "4":
            value, low, high = (float(r[k]) for k in ("dnll", "dnll_low", "dnll_high"))
            found.setdefault(r["method"], []).append(
                (levels.index(float(r["percentile"])), 1e5 * float(r["mse"]), value, value - low, high - value, r["best_mse"], r["best_model"]))
    return found


TABLES = {"tach_nguon": sources, "nguong_mo_hinh": model_thresholds, "dinh_dang": formats}
