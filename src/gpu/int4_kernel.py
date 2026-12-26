"""INT4 chạy thật trên GPU nhanh và gọn đến đâu, và có cho cùng PPL với cách khôi phục về FP32 không?

Mọi thí nghiệm khác khôi phục trọng số về FP32 rồi mới nhân, nên không nói được gì về tốc độ. Ở đây trọng số nằm trên GPU dưới dạng
INT4 đóng gói (hai mã mỗi byte) và được nhân bằng hàm có sẵn của PyTorch, ``torch._weight_int4pack_mm``:

    y_i = Σ_j [ s_ig (q_ij - 8) + o_ig ] x_j ,   o_ig = (8 - z_ig) s_ig ,   g là nhóm chứa cột j

* Group128: ``z = 8`` sau khi cộng 8 vào mã, nên ``o = 0``.
* SINQ128: scale cột ``t_j`` chuyển sang đầu vào, ``W' x = [r s (q - z)] (t ⊙ x)``, đúng công thức ở mục 2.3 của bài SINQ. Kernel không
  phải sửa gì, chỉ thêm một phép nhân từng phần tử.

Kernel nhận ``s``, ``o``, ``x`` ở BF16, nên mốc so sánh công bằng là mô hình BF16.
Chạy: ``modal run scripts/run_modal.py::study --name int4_kernel --run-id <id> --stage pilot|full``
Phụ trách: TV4.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.core.config import Config
from src.core.io import print_progress
from src.gpu.variants import GROUP_METHODS
from src.quant.quantize import quantize_groupwise, quantize_groupwise_asym
from src.quant.tv3_sinq import SinqSettings, quantize_sinq


def kernel_parts(config: Config, method: str, w: Any) -> tuple[Any, Any, Any, Any]:
    """``(mã 0..15, scale, điểm bù o, scale cột hoặc None)`` của một ma trận; scale và ``o`` có dạng ``(hàng, nhóm)``."""
    group = int(config["quantization"]["group_size"])
    rows, columns = w.shape
    col = None
    if method == "group128_quant":
        result, scales = quantize_groupwise(w, 4, group)
        codes, zeros = result.codes.reshape(rows, columns) + 8, scales * 0 + 8
    elif method == "group128_asym":
        result, scales, zeros = quantize_groupwise_asym(w, 4, group)
        codes = result.codes.reshape(rows, columns)
    elif method == "sinq128":
        out = quantize_sinq(w, 4, group, settings=SinqSettings(**config["quantization"]["sinq"]))
        codes, scales, zeros, col = out.result.codes, out.row_scales, out.zero_points, out.col_scales.reshape(-1)
    else:
        raise ValueError(f"No kernel layout for {method}")
    scales = scales.reshape(rows, columns // group)
    return codes, scales, (8 - zeros.reshape(scales.shape).to(scales.dtype)) * scales, col


def int4_linear(config: Config, method: str, w: Any, dtype: Any = None) -> Any:
    """Một lớp tuyến tính giữ ``w`` ở INT4 đóng gói; ``dtype`` là kiểu của scale và đầu vào (mặc định BF16)."""
    import torch

    dtype = dtype or torch.bfloat16
    codes, scales, offsets, col = kernel_parts(config, method, w)
    codes = codes.to(torch.uint8)
    packed = torch._convert_weight_to_int4pack((codes[:, ::2] << 4) | codes[:, 1::2], int(config["int4_kernel"]["inner_k_tiles"]))
    grid = torch.stack([scales, offsets], dim=-1).transpose(0, 1).contiguous().to(dtype)

    class Int4Linear(torch.nn.Module):
        """``x`` nhân scale cột (nếu có) rồi đi vào kernel."""

        def __init__(self) -> None:
            """Ba bộ đệm: mã đóng gói, scale cùng điểm bù, scale cột."""
            super().__init__()
            self.group, self.rows = int(config["quantization"]["group_size"]), w.shape[0]
            self.register_buffer("packed", packed)
            self.register_buffer("grid", grid)
            self.register_buffer("col", None if col is None else col.to(dtype))

        def forward(self, x: Any) -> Any:
            """``W' x`` tính thẳng từ mã INT4."""
            flat = x.reshape(-1, x.shape[-1])
            flat = flat if self.col is None else flat * self.col
            return torch._weight_int4pack_mm(flat, self.packed, self.group, self.grid).reshape(*x.shape[:-1], self.rows)

    return Int4Linear()


def load_model(scorer: Any, dtype: Any) -> Any:
    """Nạp lại checkpoint của ``scorer`` ở kiểu ``dtype``."""
    from transformers import AutoModelForCausalLM

    folder = scorer.qwen.model.config._name_or_path
    return AutoModelForCausalLM.from_pretrained(folder, dtype=dtype, attn_implementation="sdpa", local_files_only=True).to(scorer.device).eval()


def build_models(config: Config, scorer: Any) -> dict[str, Any]:
    """FP32, BF16 và ba mô hình có 196 ma trận ở INT4 đóng gói (phần còn lại BF16)."""
    torch = scorer.torch
    models = {"fp32": scorer.qwen.model, "bf16": load_model(scorer, torch.bfloat16)}
    for method in GROUP_METHODS:
        models[method] = load_model(scorer, torch.bfloat16)
    install_layers(scorer, {m: models[m] for m in GROUP_METHODS}, lambda method, w: int4_linear(config, method, w))
    return models


def install_layers(scorer: Any, models: dict[str, Any], build: Callable[[str, Any], Any]) -> None:
    """Thay 196 lớp tuyến tính của từng mô hình bằng ``build(tên mô hình, trọng số gốc)``."""
    for _, name, w in scorer.weights():
        parent, leaf = name.removesuffix(".weight").rsplit(".", 1)
        for key, model in models.items():
            setattr(model.get_submodule(parent), leaf, build(key, w))
    scorer.torch.cuda.empty_cache()


def held_bytes(model: Any) -> int:
    """Số byte của mọi tham số và bộ đệm, tensor dùng chung chỉ đếm một lần."""
    tensors = {t.data_ptr(): t.nbytes for t in (*model.parameters(), *model.buffers())}
    return int(sum(tensors.values()))


def timed(torch: Any, task: Callable[[], None]) -> float:
    """Số giây của ``task``, chờ GPU xong ở cả hai đầu."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    task()
    torch.cuda.synchronize()
    return time.perf_counter() - start


def decode_task(torch: Any, model: Any, prompt: Any, steps: int) -> Callable[[], None]:
    """Sinh ``steps`` token, mỗi lần một token, sau khi đã đọc ``prompt``; lượt đọc prompt không tính giờ."""
    first = model(input_ids=prompt, use_cache=True)
    state = dict(cache=first.past_key_values, token=first.logits[:, -1:].argmax(-1))

    def task() -> None:
        """Vòng sinh token."""
        for _ in range(steps):
            out = model(input_ids=state["token"], past_key_values=state["cache"], use_cache=True)
            state.update(cache=out.past_key_values, token=out.logits[:, -1:].argmax(-1))

    return task


def model_timing(config: Config, scorer: Any, models: dict[str, Any]) -> list[dict]:
    """Thời gian đọc một cửa sổ và sinh từng token, các mô hình xen kẽ nhau trong mỗi vòng; và bộ nhớ thêm khi đọc."""
    torch, s = scorer.torch, config["int4_kernel"]
    windows = [w for batch in scorer.batches for w in batch if len(w.token_ids) == int(config["evaluation"]["context"])]
    prompts = [torch.tensor([list(w.token_ids)], device=scorer.device) for w in windows[: int(s["windows"])]]
    rows = []
    with torch.inference_mode():
        for turn in range(int(s["warmup"]) + int(s["rounds"])):
            for name, model in models.items():
                def read(model: Any = model) -> None:
                    """Đọc mọi cửa sổ, mỗi lần một cửa sổ."""
                    for ids in prompts:
                        model(input_ids=ids, use_cache=False)
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                seconds = timed(torch, read) / len(prompts)
                extra = torch.cuda.max_memory_allocated() - before
                steps = timed(torch, decode_task(torch, model, prompts[0], int(s["decode_tokens"]))) / int(s["decode_tokens"])
                if turn >= int(s["warmup"]):
                    rows.append(dict(model=name, round=turn - int(s["warmup"]), prefill_seconds=seconds, decode_seconds=steps,
                                     held_bytes=held_bytes(model), forward_extra_bytes=int(extra)))
    return rows


def matmul_timing(config: Config, scorer: Any, models: dict[str, Any]) -> list[dict]:
    """Riêng một phép nhân của ma trận ``bench_tensor`` với 1 và 256 token, không có phần còn lại của mô hình."""
    torch, s, rows = scorer.torch, config["int4_kernel"], []
    path, dtypes = s["bench_tensor"], {"fp32": torch.float32, "fp16": torch.float16}
    with torch.inference_mode():
        for tokens in s["bench_tokens"]:
            x = torch.randn(int(tokens), models["bf16"].get_submodule(path).in_features, device=scorer.device,
                            generator=torch.Generator(scorer.device).manual_seed(int(s["seed"])))
            for turn in range(int(s["warmup"]) + int(s["rounds"])):
                for name, model in models.items():
                    layer, data = model.get_submodule(path), x.to(dtypes.get(name, torch.bfloat16))
                    seconds = timed(torch, lambda: [layer(data) for _ in range(int(s["bench_calls"]))])
                    if turn >= int(s["warmup"]):
                        rows.append(dict(model=name, tokens=int(tokens), round=turn - int(s["warmup"]),
                                         seconds=seconds / int(s["bench_calls"])))
    return rows


def parts(_config: Config) -> list[str]:
    """Một container là đủ."""
    return ["int4_kernel"]


def run_part(config: Config, assets_root: Path, _part: str, pilot: bool) -> dict[str, Any]:
    """Đo giờ, đo bộ nhớ, rồi chấm PPL của năm mô hình trên cùng cửa sổ."""
    from src.gpu.scorer import Scorer

    scorer = Scorer(config, assets_root, pilot)
    models = build_models(config, scorer)
    result = dict(timing=model_timing(config, scorer, models), matmul=matmul_timing(config, scorer, models), evaluation={})
    for number, (name, model) in enumerate(models.items(), start=1):
        scorer.qwen.model = model
        result["evaluation"][name] = scorer.score()
        median = np.median([r["decode_seconds"] for r in result["timing"] if r["model"] == name])
        print_progress(number, len(models), name, f"PPL={result['evaluation'][name]['ppl']:.4f} | {1000 * median:.2f} ms/token")
    return result
