"""Các bảng của bốn thí nghiệm về hạn chế (H1–H12), nghiên cứu chọn ngưỡng và ngân sách."""
from __future__ import annotations

from pathlib import Path

from src.core.io import read_numbers
from src.reporting.table_format import VERDICT, table


def limits_tables(results: Path) -> dict[str, str]:
    """Mọi bảng của phần hạn chế, theo khóa dùng trong ``bang_bao_cao.md``."""
    a3 = results / "a3"
    ci = lambda r, low, high: f"[{r[low]:.4f}, {r[high]:.4f}]"
    verdicts = [(r["experiment"], r["measured"], VERDICT[r["verdict"]]) for r in read_numbers(a3 / "limits_verdicts.csv")]
    split = [(r["method"], r["projection"], f'{r["median_output_ratio"]:.3f}', f'{r["median_d_size"]:.3f}', f'{r["median_d_place"]:.3f}',
              f'{r["median_d_correlation"]:.3f}', f'{r["place_lower"]}/{r["tensors"]}') for r in read_numbers(a3 / "limits_split_summary.csv")]
    noise = [(r["method"], r["grids"], f'{r["mean"]:.4f}', f'{r["sd"]:.4f}', f'{r["lowest"]:.4f} – {r["highest"]:.4f}')
             for r in read_numbers(a3 / "limits_grid_noise.csv")]
    pairs = [(f'{r["first"]} − {r["second"]}', f'{r["mean"]:.4f}', ci(r, "t_low", "t_high"), ci(r, "both_low", "both_high"),
              f'{r["cross_lower"]}/{r["cross_pairs"]}') for r in read_numbers(a3 / "limits_grid_pairs.csv")]
    scores = [(r["study"], r["where"], r["variant"], f'{r["dnll"]:.4f} {ci(r, "dnll_low", "dnll_high")}', f'{r["mse"]:.4g}')
              for r in read_numbers(a3 / "limits_scores.csv")]
    choice = [(r["documents"], f'P{100 * r["percentile"]:g}', f'{100 * r["share"]:.1f}%', f'{r["mean_regret"]:.4f}')
              for r in read_numbers(a3 / "threshold_choice.csv") if r["share"] > 0]
    budget = [(r["plan"], f'{r["minutes"]:.1f}', f'{100 * r["share_of_tenth"]:.0f}%') for r in read_numbers(a3 / "budget.csv")]
    documents = [(r["documents"], f'{r["first"]} − {r["second"]}', f'{100 * r["right_sign"]:.1f}%', f'{r["sd"]:.4f}')
                 for r in read_numbers(a3 / "budget_documents.csv")]
    return {
        "limits_verdicts": table("Dự đoán H1–H12 (du_doan_han_che.md, AI viết)", "a3/limits_verdicts.csv", ("Mã", "Đo được", "Kết quả"), verdicts),
        "limits_split": table("Ba phần của sai số đầu ra, hiệu so với Group128Asym", "a3/limits_split_summary.csv",
                              ("Phương án", "Projection", "Tỉ số sai số đầu ra", "Độ lớn", "Chỗ đặt", "Tương quan", "Chỗ đặt thấp hơn"), split),
        "limits_noise": table("ΔNLL trên tám lưới", "a3/limits_grid_noise.csv", ("Phương án", "Số lưới", "Trung bình", "SD", "Khoảng"), noise),
        "limits_pairs": table("Hiệu ΔNLL trung bình trên tám lưới", "a3/limits_grid_pairs.csv",
                              ("So sánh", "Trung bình", "Khoảng t giữa các lưới", "CI lưới và tài liệu", "Cặp lưới thấp hơn"), pairs),
        "limits_scores": table("Mọi biến thể của bốn thí nghiệm, INT4", "a3/limits_scores.csv", ("Thí nghiệm", "Bối cảnh", "Biến thể", "ΔNLL", "MSE"), scores),
        "threshold_choice": table("Chọn ngưỡng bằng n tài liệu, Group128 INT4", "a3/threshold_choice.csv",
                                  ("Số tài liệu", "Ngưỡng", "Tỉ lệ được chọn", "NLL mất thêm trung bình"), choice),
        "budget": table("Ngân sách GPU", "a3/budget.csv", ("Phương án", "Phút GPU", "So với 1/10 ngân sách"), budget),
        "budget_documents": table("Bớt tài liệu thì mất gì", "a3/budget_documents.csv", ("Số tài liệu", "So sánh", "Đúng dấu", "SD"), documents)}
