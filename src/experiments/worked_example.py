"""Cùng một ma trận 4×4, bốn phương án cho ra số nào?

Ví dụ minh họa của báo cáo: mỗi hàng là một nhóm 4 trọng số, INT4. Ma trận được chọn để dễ nhìn, không phải bằng chứng.

Đầu vào: ma trận và véctơ đầu vào viết sẵn trong tệp này.
Đầu ra: ``results/a3/worked_example.csv`` (từng ô), ``worked_example_rows.csv`` (từng hàng), ``worked_example_summary.csv``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only worked_example``
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.io import save_tables
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.quant.tv3_sinq import quantize_sinq

BITS, GROUP = 4, 4
WEIGHTS = np.array([[9, -1, -4, 1], [40, -2, 1, -2], [-4, 4, -5, -3], [-1, 3, 4, 2]], dtype=np.float64)
INPUT = np.array([1.0, 4.0, 4.0, 4.0])  # cột 1 nhận đầu vào nhỏ


def restore_all(weights: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Mã, trọng số khôi phục, bước và zero-point từng hàng, scale từng cột của bốn phương án."""
    rows, columns = weights.shape
    whole = quantize_tensor(weights, BITS, float(np.abs(weights).max()))
    group, step = quantize_groupwise_numpy(weights, BITS, GROUP)
    asym, asym_step, asym_zero = quantize_groupwise_asym(weights, BITS, GROUP)
    sinq = quantize_sinq(weights, BITS, GROUP)
    plain = lambda result, steps, zeros: dict(result=result, step=np.broadcast_to(steps, rows), zero=np.broadcast_to(zeros, rows),
                                              column=np.ones(columns))
    return {"minmax": plain(whole, whole.scale, 0), "group128_quant": plain(group, step, 0),
            "group128_asym": plain(asym, asym_step, asym_zero),
            "sinq128": dict(result=sinq.result, step=sinq.row_scales, zero=sinq.zero_points, column=sinq.col_scales, balance=sinq.balance)}


def tables(weights: np.ndarray, inputs: np.ndarray) -> dict[str, list[dict]]:
    """Ba bảng của ví dụ: từng ô, từng hàng (cột ``column_scale`` là của cột cùng số thứ tự), và tổng hợp."""
    cells, rows, summary = [], [], []
    for method, found in restore_all(weights).items():
        codes, restored = (np.asarray(v, dtype=np.float64).reshape(weights.shape) for v in (found["result"].codes, found["result"].restored))
        error = restored - weights
        cells += [dict(method=method, row=i + 1, column=j + 1, weight=weights[i, j], code=int(codes[i, j]), restored=restored[i, j],
                       squared_error=error[i, j] ** 2) for i, j in np.ndindex(weights.shape)]
        rows += [dict(method=method, row=i + 1, step=float(found["step"][i]), zero_point=int(found["zero"][i]),
                      column_scale=float(found["column"][i])) for i in range(len(weights))]
        balance = found.get("balance")
        summary.append(dict(method=method, mse=float(np.mean(error**2)), error_first_column=float(np.sum(error[:, 0] ** 2)),
                            error_other_columns=float(np.sum(error[:, 1:] ** 2)),
                            relative_output_error=float(np.sum((error @ inputs) ** 2) / np.sum((weights @ inputs) ** 2)),
                            imbalance_before=float(balance.initial[0]) if balance else "", imbalance_after=float(balance.best[0]) if balance else "",
                            round_kept=int(balance.chosen[0]) if balance else ""))
    return {"worked_example": cells, "worked_example_rows": rows, "worked_example_summary": summary}


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ba tệp ``worked_example*.csv``."""
    save_tables(config.path("results") / "a3", tables(WEIGHTS, INPUT))
    return {}
