"""Năm định dạng chạy thật trên GPU: chất lượng, bộ nhớ, và thời gian qua mọi lượt đo đã lưu.

Mỗi lượt chạy trên một máy chủ khác nên thời gian của cả mô hình đổi nhiều giữa các lượt. Trong một lượt, các mô hình chạy xen kẽ; vì vậy
chỉ so tỉ số với BF16 của cùng lượt, rồi xem tỉ số đó có giữ nguyên ở các lượt khác không.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np

from src.core.uncertainty import PairedDocuments

LABELS = {"int8": "int8_group128_quant", "int4": "int4_group128_quant", "group128_quant": "int4_group128_quant",
          "group128_asym": "int4_group128_asym", "sinq128": "int4_sinq128"}


def quality_rows(run: dict, analysis: dict) -> list[dict]:
    """PPL, ΔNLL so với FP32 và số byte nằm trên GPU của từng định dạng."""
    paired = PairedDocuments({("fp32_reference" if n == "fp32" else n): s for n, s in run["evaluation"].items()}, analysis)
    held, rows = {r["model"]: r["held_bytes"] for r in run["timing"]}, []
    for name, score in run["evaluation"].items():
        point, boot = paired.gap("fp32_reference" if name == "fp32" else name)
        low, high = paired.ci(boot)
        rows.append(dict(model=name, ppl=score["ppl"], tokens=score["total_tokens"], dnll=float(point), dnll_low=low, dnll_high=high,
                         held_bytes=held[name]))
    return rows


def _series(run: dict) -> Iterator[tuple[str, str, int, float]]:
    """Mọi số bấm giờ của một lượt: ``(phép đo, mô hình, vòng, giây)``."""
    for r in run["timing"]:
        for task in ("prefill", "decode"):
            yield task, r["model"], r["round"], r[f"{task}_seconds"]
    for r in run["matmul"]:
        yield f"matmul_{r['tokens']}", r["model"], r["round"], r["seconds"]


def speed_rows(name: str, run: dict) -> list[dict]:
    """Trung vị của từng phép đo trong một lượt, và tỉ số so với BF16 ghép theo vòng."""
    seconds = {(task, model, turn): value for task, model, turn, value in _series(run)}
    rows = []
    for task, model in dict.fromkeys(k[:2] for k in seconds):
        turns = [k[2] for k in seconds if k[:2] == (task, model)]
        values = [seconds[task, model, k] for k in turns]
        rows.append(dict(run=name, gpu=run["gpu"], task=task, model=LABELS.get(model, model), rounds=len(turns), median_seconds=float(np.median(values)),
                         fastest=min(values), slowest=max(values),
                         over_bf16=float(np.median([seconds[task, model, k] / seconds[task, "bf16", k] for k in turns]))))
    return rows


def repeat_rows(speed: list[dict]) -> list[dict]:
    """Mỗi phép đo của mỗi định dạng: khoảng của tỉ số so với BF16 qua các lượt."""
    rows = []
    for task, model in dict.fromkeys((r["task"], r["model"]) for r in speed):
        chosen = [r for r in speed if (r["task"], r["model"]) == (task, model)]
        ratios = [r["over_bf16"] for r in chosen]
        rows.append(dict(task=task, model=model, runs=len(chosen), median_seconds=float(np.median([r["median_seconds"] for r in chosen])),
                         lowest_ratio=min(ratios), highest_ratio=max(ratios)))
    return rows
