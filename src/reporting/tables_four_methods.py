"""Các bảng của lượt đo bù: ngưỡng, nguồn sai số, tám lưới của cả bốn phương án và các định dạng chạy thật."""
from __future__ import annotations

from pathlib import Path

from src.core.io import read_numbers
from src.reporting.table_format import NAMES, VERDICT, pct, table, vn


def four_method_tables(results: Path) -> dict[str, str]:
    """Mọi bảng của phần này, theo khóa dùng trong ``bang_bao_cao.md``."""
    a3 = results / "a3"
    read = lambda name: read_numbers(a3 / f"{name}.csv")
    span = lambda r, low, high, spec=".4f": f"[{vn(r[low], spec)}; {vn(r[high], spec)}]"
    head = lambda r: (NAMES[r["method"]], f'INT{r["bits"]:g}')
    marks = lambda r: ", ".join(name for name, on in (("ΔNLL thấp nhất", r["best_model"]), ("MSE thấp nhất", r["best_mse"])) if on)
    thresholds = [(*head(r), pct(r["percentile"]), f'{r["mse"]:.3e}', vn(r["ppl"], ".4f"), f'{vn(r["dnll"], ".4f")} {span(r, "dnll_low", "dnll_high")}',
                   f'{vn(r["gap"], ".4f")} {span(r, "gap_low", "gap_high")}', marks(r)) for r in read("four_thresholds")]
    sources = [(*head(r), f'{r["mse_clip"]:.3e}', f'{r["mse_round"]:.3e}', f'{vn(r["dnll_clip"], ".4f")} {span(r, "clip_low", "clip_high")}',
                f'{vn(r["dnll_round"], ".4f")} {span(r, "round_low", "round_high")}', "không xác định" if r["ratio"] == "" else f'{vn(r["ratio"], ".2f")} {span(r, "ratio_low", "ratio_high", ".2f")}')
               for r in read("four_sources")]
    noise = [(*head(r), int(r["grids"]), vn(r["mean"], ".4f"), vn(r["sd"], ".4f"), f'{vn(r["lowest"], ".4f")} – {vn(r["highest"], ".4f")}')
             for r in read("four_grid_noise")]
    pairs = [(f'INT{r["bits"]:g}', f'{NAMES[r["first"]]} − {NAMES[r["second"]]}', vn(r["mean"], ".4f"), span(r, "both_low", "both_high"),
              f'{r["cross_lower"]:g}/{r["cross_pairs"]:g}') for r in read("four_grid_pairs")]
    quality = [(r["model"], vn(r["ppl"], ".4f"), f'{vn(r["dnll"], ".4f")} {span(r, "dnll_low", "dnll_high")}', vn(r["held_bytes"] / 1e9, ".3f"))
               for r in read("format_quality")]
    speed = [(r["task"], r["model"], int(r["runs"]), vn(1e3 * r["median_seconds"], ".4g"), f'{vn(r["lowest_ratio"], ".2f")} – {vn(r["highest_ratio"], ".2f")}')
             for r in read("format_repeats")]
    verdicts = [(r["experiment"], r["measured"], VERDICT[r["verdict"]]) for r in read("four_methods_verdicts")]
    who = ("Phương án", "Bit")
    return {
        "four_verdicts": table("Dự đoán M1–M12 (du_doan_bon_phuong_an.md, AI viết)", "a3/four_methods_verdicts.csv", ("Mã", "Đo được", "Kết quả"), verdicts),
        "four_thresholds": table("ΔNLL theo ngưỡng cắt, bốn phương án", "a3/four_thresholds.csv",
                                 (*who, "Ngưỡng", "MSE", "PPL", "ΔNLL so với FP32", "Hiệu so với P100", "Cực tiểu"), thresholds),
        "four_sources": table("Tách riêng cắt và làm tròn ở P99,75, bốn phương án", "a3/four_sources.csv",
                              (*who, "MSE cắt", "MSE làm tròn", "ΔNLL cắt", "ΔNLL làm tròn", "k_clip/k_round"), sources),
        "four_noise": table("ΔNLL trên tám lưới, INT4 và INT8", "a3/four_grid_noise.csv", (*who, "Số lưới", "Trung bình", "SD", "Khoảng"), noise),
        "four_pairs": table("Hiệu ΔNLL trung bình trên tám lưới, INT4 và INT8", "a3/four_grid_pairs.csv",
                            ("Bit", "So sánh", "Trung bình", "CI lưới và tài liệu", "Cặp lưới thấp hơn"), pairs),
        "format_quality": table("Năm định dạng chạy thật trên GPU: chất lượng và bộ nhớ", "a3/format_quality.csv", ("Mô hình", "PPL", "ΔNLL so với FP32", "GB trên GPU"), quality),
        "format_speed": table("Các định dạng chạy thật trên GPU: thời gian qua các lượt đo", "a3/format_repeats.csv",
                              ("Phép đo", "Mô hình", "Số lượt", "Trung vị (ms)", "So với BF16, thấp nhất – cao nhất"), speed)}
