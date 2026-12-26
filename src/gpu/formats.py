"""Mỗi định dạng lưu chạy thật trên GPU thì nhanh và gọn đến đâu?

Năm mô hình chạy xen kẽ trong cùng một container: FP32, FP16, BF16, Group128 ở INT8 và ở INT4. INT4 dùng kernel có sẵn của PyTorch
(``src/gpu/int4_kernel.py``). PyTorch không có phép nhân INT8 theo nhóm trên CUDA, nên lớp INT8 giữ mã 8 bit trên GPU và khôi phục về
BF16 ngay trước mỗi phép nhân; thời gian khôi phục vì vậy nằm trong số đo.
Chạy: ``modal run scripts/run_modal.py::study --name formats --run-id <id> --stage pilot|full``
Phụ trách: TV4.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import Config
from src.gpu.int4_kernel import install_layers, int4_linear, load_model, matmul_timing, model_timing
from src.quant.quantize import quantize_groupwise

METHOD = "group128_quant"


def int8_linear(config: Config, w: Any) -> Any:
    """Một lớp tuyến tính giữ mã INT8 và scale BF16 của Group128; trọng số chỉ tồn tại trong lúc nhân."""
    import torch

    group = int(config["quantization"]["group_size"])
    result, scales = quantize_groupwise(w, 8, group)
    rows, columns = w.shape

    class Int8Linear(torch.nn.Module):
        """Khôi phục ``q · s`` rồi nhân."""

        def __init__(self) -> None:
            """Hai bộ đệm: mã và scale."""
            super().__init__()
            self.in_features = columns
            self.register_buffer("codes", result.codes.reshape(rows, columns // group, group).to(torch.int8))
            self.register_buffer("scales", scales.reshape(rows, columns // group, 1).to(torch.bfloat16))

        def forward(self, x: Any) -> Any:
            """``W' x`` với ``W'`` dựng tại chỗ; mã tới 127 nằm gọn trong 8 bit có nghĩa của BF16."""
            weight = (self.codes.to(torch.bfloat16) * self.scales).reshape(rows, columns)
            return torch.nn.functional.linear(x, weight)

    return Int8Linear()


def build_models(config: Config, scorer: Any) -> dict[str, Any]:
    """FP32, FP16, BF16 và hai mô hình có 196 ma trận ở INT8, INT4 (phần còn lại BF16)."""
    torch = scorer.torch
    models = {"fp32": scorer.qwen.model, "fp16": load_model(scorer, torch.float16)}
    models.update({name: load_model(scorer, torch.bfloat16) for name in ("bf16", "int8", "int4")})
    install_layers(scorer, {"int8": models["int8"], "int4": models["int4"]},
                   lambda name, w: int8_linear(config, w) if name == "int8" else int4_linear(config, METHOD, w))
    return models


def parts(_config: Config) -> list[str]:
    """Một container, để năm mô hình chạy trên cùng một GPU."""
    return ["formats"]


def run_part(config: Config, assets_root: Path, _part: str, pilot: bool) -> dict[str, Any]:
    """Đo giờ và bộ nhớ của năm mô hình, rồi chấm PPL của chúng trên cùng cửa sổ."""
    from src.gpu.scorer import Scorer

    scorer = Scorer(config, assets_root, pilot)
    models = build_models(config, scorer)
    result = dict(timing=model_timing(config, scorer, models), matmul=matmul_timing(config, scorer, models), evaluation={})
    for name, model in models.items():
        scorer.qwen.model = model
        result["evaluation"][name] = scorer.score()
        print(name, f"PPL={result['evaluation'][name]['ppl']:.4f}", flush=True)
    return result
