"""Thứ hạng và ngưỡng tìm được trên Qwen3 và WikiText-2 có giữ nguyên ở mô hình khác, văn bản khác không?

Phần ``model``: SmolLM2-1.7B trên cùng WikiText-2 test. Phần ``text``: Qwen3-1.7B-Base trên 300 nghìn token đầu của C4 tiếng Anh.
Mỗi phần chấm FP32, bốn phương án INT4 ở P100 và Group128 ở ba ngưỡng có cắt.
Chạy: ``modal run scripts/run_modal.py::study --name generalize --run-id <id> --stage pilot|full``
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import Config
from src.gpu.scorer import Scorer
from src.gpu.thresholds import tag
from src.gpu.variants import GROUP_METHODS, restore

WHERE = {"model": dict(model="smollm2"), "text": dict(text="c4")}


def parts(_config: Config) -> list[str]:
    """Hai container độc lập."""
    return list(WHERE)


def run_part(config: Config, assets_root: Path, part: str, pilot: bool) -> dict[str, Any]:
    """Điểm của FP32 và bảy cấu hình INT4 trong một bối cảnh mới."""
    settings = config["generalize"]
    bits = int(settings["bits"])
    job = lambda method, p: lambda _index, _name, w: restore(config, method, w, bits, percentile=p)
    jobs = {tag(m, 1.0): job(m, 1.0) for m in ("minmax", *GROUP_METHODS)}
    jobs.update({tag("group128_quant", float(p)): job("group128_quant", float(p)) for p in settings["percentiles"]})
    return dict(evaluation=Scorer(config, assets_root, pilot, **WHERE[part]).measure(jobs))
