"""Nếu chỉ còn một phần mười ngân sách GPU thì giữ phép đo nào, bỏ phép đo nào?

Đầu vào: ``results/gpu_runs.csv`` (số giây GPU của mọi lượt), lượt 11 cấu hình đã lưu trong ``data/saved_runs/matrix``.
Đầu ra: ``results/a3/budget.csv`` (chi phí từng phương án cắt giảm), ``results/a3/budget_documents.csv`` (bớt tài liệu thì mất gì).
Phụ trách: TV1.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only budget``

Hai cách tiết kiệm: bớt cấu hình, hoặc bớt tài liệu. Cách thứ hai được thử bằng cách bốc ngẫu nhiên n trong 62 tài liệu đã chấm, rồi xem
thứ hạng INT4 còn giống khi dùng cả 62 hay không.
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.io import read_json, read_numbers, save_tables, verify_inventory

INT4 = ("minmax_int4", "group128_quant_int4", "group128_asym_int4", "sinq128_int4")
PAIRS = (("sinq128_int4", "group128_asym_int4"), ("group128_asym_int4", "group128_quant_int4"))


def plan_rows(total: float, evaluation: dict[str, dict]) -> list[dict]:
    """Số giây của từng phương án đo, và nó chiếm bao nhiêu của một phần mười tổng ngân sách."""
    seconds = {name: score["elapsed_s"] for name, score in evaluation.items()}
    plans = {"every GPU run of the project": total, "one tenth of it": total / 10,
             "11 configurations, 62 documents": sum(seconds.values()),
             "FP32 and four INT4, 62 documents": sum(seconds[name] for name in ("fp32_reference", *INT4)),
             "one more threshold, 62 documents": float(np.median([seconds[name] for name in INT4]))}
    return [dict(plan=name, seconds=value, minutes=value / 60, share_of_tenth=value / (total / 10)) for name, value in plans.items()]


def document_rows(evaluation: dict[str, dict], settings: dict) -> list[dict]:
    """Bốc n tài liệu: bao nhiêu phần trăm lượt cho đúng dấu của mỗi hiệu, và hiệu dao động bao nhiêu."""
    nll = {name: np.array([d["nll"] for d in evaluation[name]["doc_stats"]]) for name in INT4}
    tokens = np.array([d["tokens"] for d in evaluation["fp32_reference"]["doc_stats"]], dtype=float)
    rng, rows = np.random.default_rng(settings["seed"]), []
    for count in settings["documents"]:
        chosen = np.argsort(rng.random((settings["draws"], tokens.size)), axis=1)[:, :count]
        for first, second in PAIRS:
            difference = nll[first] - nll[second]
            estimate = difference[chosen].sum(axis=1) / tokens[chosen].sum(axis=1)
            whole = float(difference.sum() / tokens.sum())
            rows.append(dict(documents=count, first=first, second=second, draws=settings["draws"], all_documents=whole,
                             right_sign=float((np.sign(estimate) == np.sign(whole)).mean()), sd=float(estimate.std(ddof=1)),
                             token_share=float(tokens[chosen].sum(axis=1).mean() / tokens.sum())))
    return rows


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi hai bảng ngân sách."""
    folder = config.path("snapshots") / config["analysis"]["coverage_snapshot"]
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    evaluation = read_json(folder / "matrix.json")["evaluation"]
    total = sum(r["gpu_function_seconds"] for r in read_numbers(config.path("results") / "gpu_runs.csv"))
    save_tables(config.path("results") / "a3", {"budget": plan_rows(total, evaluation),
                                                "budget_documents": document_rows(evaluation, config["budget"])})
    return {}
