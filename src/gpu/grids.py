"""Thứ hạng của ba phương án có đổi khi lưới lượng tử đổi một chút không?

Mỗi phương án chỉ có một lưới, nên chênh lệch giữa hai phương án lẫn cả phần may rủi của làm tròn. Ở đây bước của mỗi nhóm nhân với một
hệ số ngẫu nhiên trong ``step_span`` (tối đa +2%), lặp trên tám seed. Cùng seed thì ba phương án nhận cùng hệ số.
Chạy: ``modal run scripts/run_modal.py::study --name grids --run-id <id> --stage pilot|full``
Phụ trách: TV3.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import Config
from src.gpu.scorer import Scorer
from src.gpu.variants import GROUP_METHODS, restore, step_factors


def parts(_config: Config) -> list[str]:
    """Mỗi phương án một container; cả ba đều chấm FP32 để kiểm tra chéo."""
    return list(GROUP_METHODS)


def run_part(config: Config, assets_root: Path, method: str, pilot: bool) -> dict[str, Any]:
    """Điểm của ``method`` ở lưới gốc và ở từng lưới ngẫu nhiên."""
    settings, group = config["grids"], int(config["quantization"]["group_size"])
    bits, span = int(settings["bits"]), tuple(float(v) for v in settings["step_span"])

    def grid(seed: int):
        """Hàm khôi phục ứng với một seed."""
        return lambda index, _name, w: restore(config, method, w, bits,
                                               factors=step_factors(w.numel() // group, span, seed, index, w))

    jobs = {"base": lambda _index, _name, w: restore(config, method, w, bits)}
    jobs.update({f"grid_{seed}": grid(int(seed)) for seed in settings["grid_seeds"]})
    return dict(evaluation=Scorer(config, assets_root, pilot).measure(jobs))
