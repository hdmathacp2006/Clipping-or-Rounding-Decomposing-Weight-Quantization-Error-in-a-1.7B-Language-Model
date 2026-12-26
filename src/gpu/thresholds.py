"""Chọn ngưỡng cắt trên văn bản khác thì có còn ra P100 không?

Năm ngưỡng của mỗi phương án theo nhóm được chấm trên tám bài đầu của WikiText-2 validation (phần ``choose``); ngưỡng thắng và các ngưỡng
gần nó được chấm lại trên cả tập test (phần ``confirm``). Tập test không tham gia chọn.
Chạy: ``modal run scripts/run_modal.py::study --name thresholds --run-id <id> --stage pilot|full``
Phụ trách: TV4.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import Config
from src.gpu.scorer import Scorer
from src.gpu.variants import GROUP_METHODS, restore


def tag(method: str, percentile: float) -> str:
    """Tên biến thể, ví dụ ``sinq128@99.95``."""
    return f"{method}@{100 * percentile:g}"


def parts(_config: Config) -> list[str]:
    """Hai phần chạy song song vì danh sách ngưỡng của phần xác nhận đã ghi sẵn trong cấu hình."""
    return ["choose", "confirm"]


def run_part(config: Config, assets_root: Path, part: str, pilot: bool) -> dict[str, Any]:
    """Điểm của từng ``(phương án, ngưỡng)`` trên tập chọn hoặc tập test."""
    settings = config["thresholds"]
    bits = int(settings["bits"])
    plan = {m: settings["percentiles"] for m in GROUP_METHODS} if part == "choose" else settings["confirm"]
    job = lambda method, p: lambda _index, _name, w: restore(config, method, w, bits, percentile=p)
    jobs = {tag(m, float(p)): job(m, float(p)) for m, percentiles in plan.items() for p in percentiles}
    where = dict(text="wikitext_validation", documents=int(settings["documents"])) if part == "choose" else {}
    return dict(evaluation=Scorer(config, assets_root, pilot, **where).measure(jobs))
