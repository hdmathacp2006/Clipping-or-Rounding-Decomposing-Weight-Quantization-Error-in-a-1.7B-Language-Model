"""Đo bốn phương án trên checkpoint Qwen3-1.7B-Base ngay trong sổ tay ``Nhom01_DoAn.ipynb``.

Mỗi GPU giữ một bản mô hình FP32 và nhận một phần danh sách biến thể. Trọng số khôi phục và NLL dùng đúng các hàm của
``four_methods.py`` và ``scorer.py``, như những lượt A100 đã lưu; chỉ số tài liệu ít hơn để sổ tay chạy dưới 15 phút.
Phụ trách: TV2.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.core.config import Config
from src.core.uncertainty import PairedDocuments
from src.gpu.four_methods import Job, key, read_key, weight_job
from src.quant.strategies import STRATEGY_NAMES

REFERENCE = "fp32_reference"
SOURCES = ("clip_only", "round_only")


def live_jobs(config: Config, bits: int, split: Sequence[str], percentile: float) -> dict[str, Job]:
    """Các biến thể cần đo: bốn phương án ở P100, rồi riêng clipping và riêng rounding của các phương án trong ``split``."""
    plan = [(method, "full", 1.0) for method in STRATEGY_NAMES]
    plan += [(method, kind, percentile) for method in split for kind in SOURCES]
    return {key(method, bits, kind, p): weight_job(config, method, bits, kind, p) for method, kind, p in plan}


def first_documents(score: dict[str, Any], documents: int | None = None) -> dict[str, Any]:
    """Điểm của một lượt đã chấm, tính lại chỉ trên ``documents`` tài liệu đầu (``None``: mọi tài liệu)."""
    kept = score["doc_stats"][:documents]
    total, count = sum(d["nll"] for d in kept), sum(d["tokens"] for d in kept)
    return dict(ppl=float(np.exp(total / count)), total_nll=total, total_tokens=count, doc_stats=kept,
                **({"mse": score["mse"]} if "mse" in score else {}))


def reference_gap(first: dict[str, Any], second: dict[str, Any]) -> float:
    """Độ lệch tương đối lớn nhất của NLL giữa hai lượt trên cùng tài liệu; báo lỗi nếu số token không khớp."""
    pairs = list(zip(first["doc_stats"], second["doc_stats"], strict=True))
    if any((a["doc_index"], a["tokens"]) != (b["doc_index"], b["tokens"]) for a, b in pairs):
        raise ValueError("Two runs cover different documents or tokens")
    return max(abs(a["nll"] - b["nll"]) / b["nll"] for a, b in pairs)


def measure(config: Config, assets_root: Path, jobs: dict[str, Job], documents: int, devices: Sequence[str],
            batch_size: int) -> dict[str, dict]:
    """Điểm của FP32 và mọi biến thể trên ``documents`` tài liệu đầu của WikiText-2 test.

    Các biến thể chia đều cho ``devices``. GPU nào cũng tự chấm mốc FP32; lượt đo dừng nếu hai mốc lệch nhau quá 1e-5.
    """
    from src.gpu.scorer import Scorer

    names, count = list(jobs), len(devices)
    scorers = [Scorer(config, assets_root, pilot=False, device=device, documents=documents, batch_size=batch_size)
               for device in devices]
    shares = [{name: jobs[name] for name in names[rank::count]} for rank in range(count)]
    with ThreadPoolExecutor(count) as pool:
        parts = list(pool.map(lambda scorer, share: scorer.measure(share), scorers, shares))
    for part in parts[1:]:
        gap = reference_gap(part[REFERENCE], parts[0][REFERENCE])
        if gap > 1e-5:
            raise ValueError(f"Two GPUs disagree on the FP32 reference by {gap:.1e}")
    merged = {name: score for part in parts for name, score in part.items()}
    return {name: merged[name] for name in (REFERENCE, *names)}


def effect_rows(results: dict[str, dict], analysis: dict[str, Any]) -> list[dict[str, Any]]:
    """PPL, MSE của weight và ΔNLL/token kèm CI ghép cặp theo tài liệu của mọi biến thể trong ``results``."""
    paired = PairedDocuments(results, analysis)
    rows = []
    for name, score in results.items():
        if name == REFERENCE:
            continue
        point, boot = paired.gap(name)
        low, high = paired.ci(boot)
        rows.append(dict(read_key(name), name=name, ppl=score["ppl"], mse=score["mse"], dnll=float(point), low=low, high=high))
    return rows
