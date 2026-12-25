"""Nếu phạt sai số cắt nặng hơn đúng bằng mức đo trên mô hình thì ngưỡng nào thắng?

Đầu vào: ``results/a3/blocks_sweep.csv`` (thí nghiệm ``blocks``) và ``source_contrasts.csv`` (``gpu_sources``).
Đầu ra: ``results/a3/k_rule.csv``.
Phụ trách: TV2.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only k_rule``
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.io import read_csv_rows, read_numbers, save_table


def k_rule(config: Config, curves, contrasts):
    """Phân vị làm nhỏ nhất ``k·mse_clip + mse_round + mse_cross`` của từng khối.

    ``k = k_clip/k_round`` đo trên mô hình với cùng lưới; luật được tính ở giá trị đo và ở hai đầu CI. ``k = 1`` là cực tiểu MSE thường.
    """
    rule = config["a3"]["k_rule"]
    measured = {r["contrast"]: r for r in contrasts}
    for label, granularity in rule["sources"].items():
        for bits in config["quantization"]["bits"]:
            ratio = measured.get(f"{label} INT{bits}: k_clip/k_round")
            if ratio is None:
                continue
            extra = measured[f"{label} INT{bits}: dnll(full) - dnll(clip) - dnll(round)"]
            ks = {"mse_min": 1.0, "k_low": float(ratio["low"]), "k_point": float(ratio["point"]),
                  "k_high": float(ratio["high"])}
            rows = [r for r in curves if (r["bits"], r["granularity"]) == (bits, granularity)]
            for which, k in ks.items():
                best = {}
                for r in rows:
                    score = k * r["mse_clip"] + r["mse_round"] + r["mse_cross"]
                    if r["tensor"] not in best or score < best[r["tensor"]][0]:
                        best[r["tensor"]] = (score, r["percentile"])
                p = np.array([v[1] for v in best.values()])
                yield dict(source=label, granularity=granularity, bits=bits, k_choice=which, k=k,
                           tensors=p.size, median_p=float(np.median(p)), min_p=float(p.min()), max_p=float(p.max()),
                           share_p100=float(np.mean(p == 1.0)),
                           superadditive_dnll=float(extra["point"]))


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/a3/k_rule.csv`` từ đường cong của ``blocks`` và tỉ số k của ``gpu_sources``."""
    folder = config.path("results") / "a3"
    curves = read_numbers(folder / "blocks_sweep.csv")
    save_table(folder / "k_rule.csv", list(k_rule(config, curves, read_csv_rows(folder / "source_contrasts.csv"))))
    return {}
