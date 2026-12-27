"""Chấm các dự đoán tuần 8 về MinMax, Group128Asym và Group128 (``report/du_doan.md``, commit e2e68de, 07/12/2026).

Số đo lấy từ hai bảng CPU trên dữ liệu tổng hợp: ngoại lai theo mật độ và lưới lệch tâm.
Phụ trách: TV1.
"""
from __future__ import annotations

from pathlib import Path

from src.core.io import read_csv_rows


def score_week8(criteria: dict, results: Path) -> list[dict]:
    """Mỗi dự đoán một dòng phán quyết, kèm tệp nguồn. ``criteria``: ``a3.week8_criteria`` của ``config.yaml``."""
    source, shift_source = "a3/outlier_reversal_summary.csv", "a3/midpoint_shift.csv"
    density = {(r["severity"], float(r["p_times_group"]), r["method"]): r
               for r in read_csv_rows(results / source) if r["group_size"] == "128"}
    clean, dense = density[("4", 0.0, "group128_quant")], density[("8", 4.0, "group128_quant")]
    drop = 1 - float(clean["method_mse"]) / float(clean["minmax_mse"])
    gap = abs(float(dense["method_mse"]) / float(dense["minmax_mse"]) - 1)
    shifts = [s for s in read_csv_rows(results / shift_source) if float(s["midrange_over_span"]) > 0]
    wins = sum(float(s["asymmetric_mse"]) < float(s["symmetric_mse"]) for s in shifts)
    rows = (
        ("TV1", "Laplace sạch, INT4: Group128 giảm MSE ≥ 50% so với MinMax (30 seed)", f"giảm {100 * drop:.1f}%", drop >= criteria["tv1_drop"], source),
        ("TV3", "Mọi điểm có độ lệch tâm dương đều ưu tiên Asym", f"Asym thấp hơn ở {wins}/{len(shifts)} điểm",
         wins == len(shifts), shift_source),
        ("TV4", "p = 1/32, 8σ: > 95% nhóm chứa ngoại lai và MSE Group128 trong 5% của MinMax",
         f"{100 * float(dense['groups_hit']):.1f}% nhóm, chênh MSE {100 * gap:.1f}%",
         float(dense["groups_hit"]) > criteria["tv4_groups_hit"] and gap <= criteria["tv4_gap"], source),
    )
    return [dict(prediction=code, owner=code, statement=text, measured=measured, verdict="Đúng" if ok else "Sai", source=where)
            for code, text, measured, ok, where in rows]
