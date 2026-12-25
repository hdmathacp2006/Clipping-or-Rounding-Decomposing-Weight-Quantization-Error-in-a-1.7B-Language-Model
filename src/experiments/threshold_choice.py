"""Cần chấm bao nhiêu tài liệu thì chọn đúng ngưỡng cắt cho mô hình?

Đầu vào: NLL từng tài liệu của Group128 INT4 ở sáu ngưỡng, trong ``data/saved_runs/mechanism`` (lượt GPU đã lưu).
Đầu ra: ``results/a3/threshold_choice.csv``.
Phụ trách: TV4.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only threshold_choice``

Mỗi lần thử bốc ngẫu nhiên n tài liệu, chọn ngưỡng có ΔNLL thấp nhất trên n tài liệu đó, rồi đo ngưỡng vừa chọn trên các tài liệu còn
lại. ``regret`` là phần NLL/token mất thêm so với P100 trên phần còn lại.
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.io import read_json, save_table, verify_inventory


def threshold_scores(config: Config) -> tuple[list[float], np.ndarray, np.ndarray]:
    """``(các phân vị, NLL dạng (phân vị, tài liệu), số token từng tài liệu)`` của lượt P99,9 đã lưu."""
    folder = config.path("snapshots") / config["mechanism"]["snapshot"]
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    found: dict[float, list[dict]] = {}
    for name in sorted(set(files) - {"layers.json"}):
        for score in read_json(folder / name)["result"].values():
            if score.get("job", {}).get("kind") == "full":
                found.setdefault(float(score["job"]["percentile"]), score["doc_stats"])
    percentiles = sorted(found)
    nll = np.array([[d["nll"] for d in found[p]] for p in percentiles])
    return percentiles, nll, np.array([d["tokens"] for d in found[percentiles[-1]]], dtype=float)


def choose_from_subsets(percentiles: list[float], nll: np.ndarray, tokens: np.ndarray, settings: dict) -> list[dict]:
    """Tỉ lệ mỗi ngưỡng được chọn và NLL mất thêm trên phần còn lại, theo số tài liệu dùng để chọn."""
    rng, rows, last = np.random.default_rng(settings["seed"]), [], percentiles.index(1.0)
    for count in settings["documents"]:
        order = np.argsort(rng.random((settings["draws"], tokens.size)), axis=1)
        inside = np.zeros((settings["draws"], tokens.size))
        np.put_along_axis(inside, order[:, :count], 1.0, axis=1)
        used, rest = inside @ tokens, (1 - inside) @ tokens
        chosen = (inside @ nll.T / used[:, None]).argmin(axis=1)
        outside = (1 - inside) @ nll.T / rest[:, None]
        regret = outside[np.arange(len(chosen)), chosen] - outside[:, last]
        for index, percentile in enumerate(percentiles):
            rows.append(dict(documents=count, median_tokens=float(np.median(used)), percentile=percentile, draws=settings["draws"],
                             share=float((chosen == index).mean()), mean_regret=float(regret.mean()), max_regret=float(regret.max())))
    return rows


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/a3/threshold_choice.csv``."""
    save_table(config.path("results") / "a3" / "threshold_choice.csv",
               choose_from_subsets(*threshold_scores(config), config["threshold_choice"]))
    return {}
