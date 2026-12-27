"""Ghép mọi bảng số của báo cáo thành một tệp Markdown, mỗi bảng có liên kết tới CSV nguồn.

Đầu vào: các CSV trong ``results/``; thời gian lấy từ lượt đã lưu, không phải lượt vừa chạy. Các bảng dựng ở ``tables_*.py``.
Đầu ra: ``results/bang_bao_cao.md``.
Phụ trách: TV1.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only report_tables``
"""
from __future__ import annotations

from pathlib import Path

from src.core.config import Config
from src.core.io import atomic_write_text
from src.reporting.tables_cost import complexity_table, copy_model_table, coverage_table, dequant_table, interval_table, matmul_table, memory_table
from src.reporting.tables_decision import decision_table
from src.reporting.tables_deployment import deployment_tables
from src.reporting.tables_four_methods import four_method_tables
from src.reporting.tables_limits import limits_tables
from src.reporting.tables_model import gpu_tables, mechanism_table, sinq_output_table, sources_table, threshold_curve_table
from src.reporting.tables_predictions import p999_verdicts_table, predictions_table, sinq_verdicts_table, week8_table
from src.reporting.tables_weight import bounds_table, group_grid_table, k_rule_table, signal_table, sinq_reversal_table, sinq_traits_table, study_tables, switch_table, tile_methods_table, tiles_table, traits_table


def write_report_tables(results: Path) -> None:
    """Dựng mọi bảng theo thứ tự rồi ghi tệp Markdown."""
    blocks = study_tables(results) | {
        "sources": sources_table(results),
        "tiles": tiles_table(results),
        "tile_methods": tile_methods_table(results),
        "sinq_reversal": sinq_reversal_table(results),
        "sinq_traits": sinq_traits_table(results),
        "sinq_verdicts": sinq_verdicts_table(results),
        "complexity": complexity_table(results),
        "decision": decision_table(results),
        "sinq_output": sinq_output_table(results),
        "traits": traits_table(results),
        "dequant": dequant_table(results),
        "k_rule": k_rule_table(results),
        "signal": signal_table(results),
        "bounds": bounds_table(results),
        "memory": memory_table(results),
        "copy_model": copy_model_table(results),
        "matmul": matmul_table(results),
        "coverage": coverage_table(results),
        "intervals": interval_table(results),
        "group_grid": group_grid_table(results),
        "predictions": predictions_table(results),
        "switch": switch_table(results),
        "threshold_curve": threshold_curve_table(results),
        "mechanism": mechanism_table(results),
        "week8": week8_table(results),
        "p999_verdicts": p999_verdicts_table(results),
    } | limits_tables(results) | deployment_tables(results) | four_method_tables(results) | gpu_tables(results)
    body = "\n\n".join(f"<!-- {key} -->\n{content}" for key, content in blocks.items())
    atomic_write_text(results / "bang_bao_cao.md", "# Bảng số liệu dùng trong báo cáo\n\n" + body + "\n")


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/bang_bao_cao.md``."""
    write_report_tables(config.path("results"))
    return {}
