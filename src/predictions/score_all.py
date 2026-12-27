"""Chấm mọi tệp dự đoán của nhóm bằng số đo đã có trong ``results/``.

Câu hỏi: dự đoán viết trước khi đo đúng ở đâu và sai ở đâu?
Đầu vào: các CSV do những thí nghiệm khác ghi; ``report/du_doan*.md`` là nơi ghi lời dự đoán.
Đầu ra: ``results/a3/week8_verdicts.csv``, ``e1_e3_verdicts.csv``, ``sinq_verdicts.csv``.
Phụ trách: TV1.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only predictions``
"""
from __future__ import annotations

from src.core.config import Config
from src.core.io import save_tables
from src.predictions.early import score_e1_e3
from src.predictions.sinq import score_sinq
from src.predictions.week8 import score_week8


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi phán quyết của dự đoán tuần 8, E1–E3 và S1–S6."""
    results, a3 = config.path("results"), config["a3"]
    save_tables(results / "a3", {"e1_e3_verdicts": score_e1_e3(a3["e1_e3_criteria"], results),
                                 "week8_verdicts": score_week8(a3["week8_criteria"], results)})
    score_sinq(config)
    return {}
