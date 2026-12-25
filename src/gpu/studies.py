"""Danh sách các thí nghiệm GPU mà ``scripts/run_modal.py::study`` chạy được.

Mỗi thí nghiệm có ``parts(config)`` (tên các container chạy song song) và ``run(config, assets, part, pilot)`` trả một dict JSON.
Bản lưu nằm ở ``data/saved_runs/<folder>/<run-id>/<stage>/<part>.json``.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from src.core.config import Config
from src.gpu import decompose, formats, four_methods, generalize, gpu_holdout, grids, int4_kernel, output_split, sensitivity, threshold_mechanism, thresholds
from src.gpu.matrix import ExperimentRunner
from src.quant.strategies import STRATEGY_NAMES


@dataclass(frozen=True, slots=True)
class Study:
    """Một thí nghiệm GPU; ``extra_assets`` cho biết nó có cần mô hình hay văn bản tải thêm không."""

    folder: str
    parts: Callable[[Config], list[str]]
    run: Callable[[Config, Path, str, bool], dict[str, Any]]
    extra_assets: bool = False


def _matrix(config: Config, assets: Path, _part: str, pilot: bool) -> dict[str, Any]:
    """Ma trận PPL chính: quét MSE trọng số rồi chấm mọi cấu hình lưu trữ."""
    with tempfile.TemporaryDirectory() as work:
        runner = ExperimentRunner(config, assets, work, "matrix")
        start = perf_counter()
        sweep = runner.sweep()
        middle = perf_counter()
        evaluation = runner.evaluate(pilot=pilot)
        return dict(sweep=sweep, evaluation=evaluation, strategy_names=list(STRATEGY_NAMES),
                    sweep_seconds=middle - start, evaluation_seconds=perf_counter() - middle)


def _decompose(config: Config, assets: Path, _part: str, pilot: bool) -> dict[str, Any]:
    """Riêng cắt và riêng làm tròn, theo ``decompose_run`` trong cấu hình."""
    specs = [{**s, "bits": list(s["bits"]), "kinds": list(s["kinds"])} for s in decompose.run_specs(config)]
    return dict(specs=specs, evaluation=decompose.evaluate_sources(config, assets, pilot=pilot))


def _holdout(config: Config, assets: Path, _part: str, pilot: bool) -> dict[str, Any]:
    """E5 và E13."""
    return dict(jobs=[list(j) for j in gpu_holdout.jobs(config)], evaluation=gpu_holdout.evaluate_holdout(config, assets, pilot=pilot))


def _mechanism(config: Config, assets: Path, part: str, pilot: bool) -> dict[str, Any]:
    """Một nhóm việc của nghiên cứu P99,9, hoặc phép đo sai số đầu ra của mọi tầng (``layers``)."""
    if part == "layers":
        return dict(result=threshold_mechanism.layer_errors(config, assets, pilot))
    return dict(result=threshold_mechanism.evaluate_jobs(config, assets, part, pilot))


STUDIES: dict[str, Study] = {
    "matrix": Study("matrix", lambda c: ["matrix"], _matrix),
    "decompose": Study("decompose", lambda c: ["decompose"], _decompose),
    "holdout": Study("holdout_gpu", lambda c: ["holdout"], _holdout),
    "mechanism": Study("mechanism", lambda c: [*threshold_mechanism.job_groups(c), "layers"], _mechanism),
    "mechanism_local": Study("mechanism", lambda c: list(threshold_mechanism.local_groups(c)), _mechanism),
    "mechanism_layers": Study("mechanism", lambda c: ["layers"], _mechanism),
    "output_split": Study("output_split", output_split.parts, output_split.run_part),
    "grids": Study("grids", grids.parts, grids.run_part),
    "thresholds": Study("thresholds", thresholds.parts, thresholds.run_part, extra_assets=True),
    "generalize": Study("generalize", generalize.parts, generalize.run_part, extra_assets=True),
    "int4_kernel": Study("int4_kernel", int4_kernel.parts, int4_kernel.run_part),
    "four_methods": Study("four_methods", four_methods.parts, four_methods.run_part),
    "formats": Study("formats", formats.parts, formats.run_part),
    "sensitivity": Study("sensitivity", sensitivity.parts, sensitivity.run_part),
}
