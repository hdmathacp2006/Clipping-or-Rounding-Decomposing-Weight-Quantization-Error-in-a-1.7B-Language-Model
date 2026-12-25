"""Các bảng của kernel INT4 thật, độ nhạy theo hướng và phép đo thời gian trên máy chủ."""
from __future__ import annotations

from pathlib import Path

from src.core.io import read_numbers
from src.reporting.table_format import VERDICT, table


def deployment_tables(results: Path) -> dict[str, str]:
    """Mọi bảng của phần này, theo khóa dùng trong ``bang_bao_cao.md``."""
    a3, server = results / "a3", results / "tv3/server"
    ci = lambda r, low, high: f"[{r[low]:.4f}, {r[high]:.4f}]"
    verdicts = [(r["experiment"], r["measured"], VERDICT[r["verdict"]]) for r in read_numbers(a3 / "deployment_verdicts.csv")]
    quality = [(r["model"], f'{r["ppl"]:.4f}', f'{r["dnll"]:.4f} {ci(r, "dnll_low", "dnll_high")}', f'{r["restored_dnll"]:.4f}',
                f'{r["dnll_over_bf16"]:.4f} {ci(r, "over_bf16_low", "over_bf16_high")}', f'{r["held_bytes"] / 1e9:.3f}', f'{r["file_bytes"] / 1e9:.3f}')
               for r in read_numbers(a3 / "kernel_quality.csv")]
    speed = [(r["task"], r["model"], f'{1e3 * r["median_seconds"]:.4g}', f'{1e3 * r["fastest"]:.4g} – {1e3 * r["slowest"]:.4g}',
              f'{r["over_bf16"]:.2f}', f'{r["over_asym"]:.2f}') for r in read_numbers(a3 / "kernel_speed.csv")]
    variants = [(r["label"], r["source"], f'{r["first"]:.4f} {ci(r, "first_low", "first_high")}', f'{r["second"]:.4f} {ci(r, "second_low", "second_high")}',
                 f'{r["second_separate"]:.4f}', f'{r["predicted"]:.4f}', "" if r["measured"] == "" else f'{r["measured"]:.4f}')
                for r in read_numbers(a3 / "sensitivity_variants.csv")]
    tensors = [(r["layer"], r["projection"], f'{r["p100"]:.4f}', f'{r["p999"]:.4f}', f'{r["increase"]:.4f}')
               for r in sorted(read_numbers(a3 / "sensitivity_tensors.csv"), key=lambda r: -r["increase"])[:10]]
    growth = [(r["method"], r["phase"], f'{r["ns_half"]:.3g}', f'{r["ns_whole"]:.3g}', f'{r["growth"]:.2f}')
              for r in read_numbers(server / "doubling.csv")]
    rounds = [(int(r["points"]), f'{r["ns_per_weight_per_round"]:.2f}', f'{r["ns_per_weight_fixed"]:.2f}', f'{r["slope"]:.2f} {ci(r, "ci_low", "ci_high")}')
              for r in read_numbers(server / "balance_slope.csv")]
    return {
        "deployment_verdicts": table("Dự đoán K1–K4, R1–R6 (du_doan_kernel_do_nhay.md, AI viết)", "a3/deployment_verdicts.csv",
                                     ("Mã", "Đo được", "Kết quả"), verdicts),
        "kernel_quality": table("INT4 chạy thật trên GPU: chất lượng và bộ nhớ", "a3/kernel_quality.csv",
                                ("Mô hình", "PPL", "ΔNLL so với FP32", "ΔNLL khi khôi phục về FP32", "ΔNLL so với BF16", "GB trên GPU", "GB tệp"), quality),
        "kernel_speed": table("INT4 chạy thật trên GPU: thời gian", "a3/kernel_speed.csv",
                              ("Phép đo", "Mô hình", "Trung vị (ms)", "Nhanh nhất – chậm nhất", "So với BF16", "So với Group128Asym"), speed),
        "sensitivity_variants": table("ΔNLL dự báo từ gradient và ma trận Fisher", "a3/sensitivity_variants.csv",
                                      ("Biến thể", "Nguồn", "Bậc một", "Bậc hai", "Bậc hai, từng ma trận", "Tổng dự báo", "Đo được"), variants),
        "sensitivity_tensors": table("Mười ma trận có mức tăng dự báo lớn nhất từ P100 lên P99,9 (Group128)", "a3/sensitivity_tensors.csv",
                                     ("Layer", "Projection", "P100", "P99,9", "Tăng"), tensors),
        "server_doubling": table("N gấp đôi thì thời gian tăng mấy lần, trên máy chủ", "tv3/server/doubling.csv",
                                 ("Phương án", "Pha", "ns/weight ở N nhỏ hơn", "ns/weight ở N gấp đôi", "Thời gian tăng"), growth),
        "balance_rounds": table("Thời gian cân bằng của SINQ128 theo số vòng K, trên máy chủ", "tv3/server/balance_slope.csv",
                                ("Số giá trị K", "ns/weight mỗi vòng", "ns/weight cố định", "Độ dốc log–log"), rounds)}
