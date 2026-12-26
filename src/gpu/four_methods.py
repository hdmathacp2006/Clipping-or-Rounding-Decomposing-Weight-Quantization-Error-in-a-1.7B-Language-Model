"""Cả bốn phương án được đo ở cùng bộ ngưỡng, cùng phép tách nguồn và cùng số lưới, ở INT4 và INT8.

Các lượt trước chỉ quét ngưỡng dày cho Group128, chỉ tách nguồn ở Group128 và SINQ128, và chỉ lặp lưới ở INT4. Tệp này đo phần còn
thiếu trên cùng Qwen3-1.7B-Base và cùng 62 tài liệu. Tên biến thể: ``<phương án>/int<bit>/<loại>@<phân vị>`` hoặc
``<phương án>/int<bit>/grid_<seed>@<phân vị>``.
Chạy: ``modal run scripts/run_modal.py::study --name four_methods --run-id <id> --stage pilot|full``
Phụ trách: TV3.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.core.config import Config
from src.gpu.decompose import source_variants
from src.gpu.variants import restore, step_factors
from src.quant.tv3_sinq import SinqSettings

SOURCE_NAMES = {"minmax": "minmax", "group128_quant": "group", "group128_asym": "group_asym", "sinq128": "sinq"}
Job = Callable[[int, str, Any], Any]


def key(method: str, bits: int, kind: str, percentile: float) -> str:
    """Tên biến thể, ví dụ ``minmax/int4/clip_only@99.75``."""
    return f"{method}/int{bits}/{kind}@{100 * percentile:g}"


def read_key(name: str) -> dict[str, Any]:
    """Ngược lại của ``key``."""
    method, bits, rest = name.split("/")
    kind, percentile = rest.split("@")
    return dict(method=method, bits=int(bits.removeprefix("int")), kind=kind, percentile=round(float(percentile) / 100, 9))


def jobs_of(config: Config) -> dict[str, dict[str, dict[str, Any]]]:
    """Mỗi phần (một container) → các biến thể của nó, đọc từ ``four_methods.parts`` trong cấu hình."""
    plan: dict[str, dict[str, dict[str, Any]]] = {}
    for part, items in config["four_methods"]["parts"].items():
        jobs: dict[str, dict[str, Any]] = {}
        for item in items:
            kinds = [f"grid_{s}" for s in config["grids"]["grid_seeds"]] if item.get("grids") else item.get("kinds", ["full"])
            for percentile in item["percentiles"]:
                for kind in kinds:
                    job = dict(method=item["method"], bits=int(item["bits"]), kind=kind, percentile=float(percentile))
                    jobs[key(**job)] = job
        plan[part] = jobs
    return plan


def weight_job(config: Config, method: str, bits: int, kind: str, percentile: float) -> Job:
    """Hàm khôi phục một ma trận cho một biến thể."""
    quant = config["quantization"]
    group, span = int(quant["group_size"]), tuple(float(v) for v in config["grids"]["step_span"])

    def grid(index: int, _name: str, w: Any) -> Any:
        """Lưới lệch: mỗi bước nhân một hệ số ngẫu nhiên. MinMax chỉ có một bước nên nhận một hệ số cho cả ma trận."""
        steps = 1 if method == "minmax" else w.numel() // group
        return restore(config, method, w, bits, percentile=percentile, factors=step_factors(steps, span, int(kind[5:]), index, w))

    def source(_index: int, _name: str, w: Any) -> Any:
        """Đầy đủ, riêng cắt hoặc riêng làm tròn."""
        if kind == "full":
            return restore(config, method, w, bits, percentile=percentile)
        return source_variants(w, bits, SOURCE_NAMES[method], percentile, group, SinqSettings(**quant["sinq"]))[0][kind]

    return grid if kind.startswith("grid_") else source


def parts(config: Config) -> list[str]:
    """Các container chạy song song; mỗi container tự chấm FP32 để kiểm tra chéo."""
    return list(config["four_methods"]["parts"])


def run_part(config: Config, assets_root: Path, part: str, pilot: bool) -> dict[str, Any]:
    """Điểm của FP32 và mọi biến thể trong một phần."""
    from src.gpu.scorer import Scorer

    jobs = {name: weight_job(config, **job) for name, job in jobs_of(config)[part].items()}
    settings = config["four_methods"]
    scorer = Scorer(config, assets_root, pilot, batch_size=int(settings["batch_size"]),
                    expected=None if pilot else config.root / settings["fp32_reference"])
    return dict(evaluation=scorer.measure(jobs))
