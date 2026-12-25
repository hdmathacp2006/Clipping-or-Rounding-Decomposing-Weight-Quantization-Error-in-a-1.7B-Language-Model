"""Riêng cắt, hoặc riêng làm tròn, làm hại mô hình bao nhiêu?

Đặt ``e_clip = w - clamp(w)`` và ``e_round = clamp(w) - restored`` (phân rã trong ``src/quant/quantize.py``). Lượng tử đầy đủ gây ra
``e_clip + e_round``; hai biến thể dưới đây chỉ gây ra một phần:

    clip_only  = clamp(w)                    -> SSE = sum_clip
    round_only = w - clamp(w) + restored     -> SSE = sum_round (bằng 0 ở trọng số bị cắt)

Đầu vào: ``data/saved_runs/decompose/`` (GPU: ``modal run scripts/run_modal.py::study --name decompose``).
Đầu ra: ``results/a3/source_harm.csv``, ``source_contrasts.csv``.
Phụ trách: TV2.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only gpu_sources``
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import Config
from src.core.history import without_retired
from src.core.io import read_json, save_tables, verify_inventory
from src.quant.ops_base import is_torch_tensor
from src.quant.quantize import ErrorBreakdown, QuantResult, qmax_for_bits, quantize_groupwise, quantize_groupwise_asym, quantize_tensor
from src.quant.tv3_sinq import SinqSettings, quantize_sinq


KINDS = ("full", "clip_only", "round_only")


def run_specs(config: Config) -> list[dict[str, Any]]:
    """Các biến thể của lượt GPU kế tiếp, đọc từ ``config["decompose_run"]``: phương án, ngưỡng, cỡ nhóm, số bit, loại."""
    run = config["decompose_run"]
    return [dict(label=s["label"], method=s["method"], percentile=float(s.get("percentile", 1.0)),
                 group=int(s.get("group", config["quantization"]["group_size"])),
                 bits=tuple(s.get("bits", run["bits"])), kinds=tuple(s.get("kinds", ("full",)))) for s in run["specs"]]


def quantize_group_with_bound(values: Any, bits: int, percentile: float, group_size: int) -> tuple[QuantResult, Any]:
    """Lượng tử nhóm đối xứng, trả thêm ngưỡng cắt của từng phần tử."""
    result, scales = quantize_groupwise(values, bits, group_size, percentile=percentile)
    bounds = scales * qmax_for_bits(bits)
    if is_torch_tensor(values):
        return result, bounds.repeat_interleave(group_size)[: values.numel()].reshape(values.shape)
    return result, np.repeat(bounds, group_size)[: values.size].reshape(values.shape)


def clamp_to_codes(values: Any, bits: int, group_size: int, scales: Any, zero_points: Any, columns: Any = 1.0) -> Any:
    """Trọng số bị giới hạn trong vùng mà mã ``0 .. 2^b - 1`` biểu diễn được: ``(code - z) * scale * column``."""
    if is_torch_tensor(values):
        spread = lambda x: x.to(values.dtype).repeat_interleave(group_size).reshape(values.shape)
    else:
        spread = lambda x: np.repeat(np.asarray(x, dtype=np.float64), group_size).reshape(values.shape)
    step, zero = spread(scales) * columns, spread(zero_points)
    return values.clip(-zero * step, ((1 << bits) - 1 - zero) * step)


def source_variants(values: Any, bits: int, method: str, percentile: float = 1.0, group_size: int = 128,
                    sinq: SinqSettings = SinqSettings()) -> tuple[dict[str, Any], ErrorBreakdown]:
    """``{"full", "clip_only", "round_only"}`` và phân rã sai số của một ma trận.

    ``method``: ``minmax``, ``group`` (đối xứng), ``group_asym`` hoặc ``sinq`` (cần ma trận 2 chiều).
    """
    if method == "minmax":
        result = quantize_tensor(values, bits, float(abs(values).max()))
        clipped = values.clip(-result.threshold, result.threshold)
    elif method == "group":
        result, bound = quantize_group_with_bound(values, bits, percentile, group_size)
        clipped = values.clip(-bound, bound)
    elif method == "group_asym":
        result, scales, zero_points = quantize_groupwise_asym(values, bits, group_size, percentile=percentile)
        clipped = clamp_to_codes(values, bits, group_size, scales, zero_points)
    elif method == "sinq":
        out = quantize_sinq(values, bits, group_size, percentile=percentile, settings=sinq)
        result = out.result
        clipped = clamp_to_codes(values, bits, group_size, out.row_scales, out.zero_points, out.col_scales)
    else:
        raise ValueError(f"Unknown method {method!r}")
    return {"full": result.restored, "clip_only": clipped,
            "round_only": values - clipped + result.restored}, result.breakdown


def _paired_draws(analysis: dict, tokens: np.ndarray) -> np.ndarray:
    """Chỉ số tài liệu của mọi lượt bootstrap; dùng chung cho mọi biến thể để tỉ số và hiệu giữ được tính ghép cặp."""
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    return rng.integers(0, tokens.size, size=(analysis["bootstrap_samples"], tokens.size))


def _harm_row(run_id: str, key: str, score: dict, point: float, low: float, high: float) -> dict:
    """Một dòng ``source_harm.csv``: MSE theo nguồn và ΔNLL/token của một biến thể so với FP32."""
    parts = score["breakdown"]
    return dict(run_id=run_id, variant=key, method=score["method"], bits=score["bits"], kind=score["kind"], n=parts["n"],
                ppl=score["ppl"], delta_ppl=score["delta_ppl"], mse=score["mse"], mse_clip=parts["mse_clip"],
                mse_round=parts["mse_round"], dnll=point, dnll_low=low, dnll_high=high,
                k=point / score["mse"] if score["mse"] else "", percentile=score.get("percentile", ""),
                logits_relative_l2=score.get("logits_relative_l2", ""), logits_kl=score.get("logits_kl", ""),
                logits_positions=score.get("logits_positions", ""))


def _comparisons(results: dict[str, dict], point: dict[str, float], boot: dict[str, np.ndarray]):
    """Các phép so ``(tên, giá trị, mẫu bootstrap)`` của một lượt chạy.

    Gồm tỉ số k cắt/tròn, phần ΔNLL vượt tổng hai nguồn, SINQ64 trừ Asym64, và mỗi ngưỡng của Group128 trừ P100.
    """
    for bits in (4, 8):
        for label in ("group128_p9975", "sinq128_p9975"):
            clip, rnd, full = (f"{label}_int{bits}_{kind}" for kind in ("clip_only", "round_only", "full"))
            if not {clip, rnd, full} <= set(results):
                continue
            m_clip, m_round = results[clip]["mse"], results[rnd]["mse"]
            yield (f"{label} INT{bits}: k_clip/k_round", (point[clip] / m_clip) / (point[rnd] / m_round),
                   (boot[clip] / m_clip) / (boot[rnd] / m_round))
            yield (f"{label} INT{bits}: dnll(full) - dnll(clip) - dnll(round)",
                   point[full] - point[clip] - point[rnd], boot[full] - boot[clip] - boot[rnd])
        asym64, sinq64 = (f"{name}_int{bits}_full" for name in ("group64_asym", "sinq64"))  # cỡ nhóm của bài SINQ
        if {asym64, sinq64} <= set(results):
            yield (f"INT{bits}: dnll(SINQ64) - dnll(Group64Asym)", point[sinq64] - point[asym64], boot[sinq64] - boot[asym64])
        p100 = f"group128_p100_int{bits}_full"
        for key in sorted(results):
            score = results[key]
            if key == p100 or p100 not in results or score["bits"] != bits or score["kind"] != "full" \
                    or not score["method"].startswith("group128_p"):
                continue
            name = {"group128_p9975": "P99.75"}.get(score["method"], f'P{100 * score["percentile"]:g}')
            yield f"Group128 INT{bits}: dnll({name}) - dnll(P100)", point[key] - point[p100], boot[key] - boot[p100]


def analyze_sources(config: Config, stage: str = "full") -> tuple[list[dict], list[dict]]:
    """Đọc lại các lượt ``decompose`` đã lưu: tác hại của từng nguồn sai số và các phép so ghép cặp, CI 95%.

    ``dnll`` là mức tăng NLL mỗi token so với FP32; ``k = dnll / MSE``.
    """
    analysis = config["analysis"]
    alpha = (1 - analysis["confidence"]) / 2
    ends = lambda samples: np.quantile(samples, [alpha, 1 - alpha])
    harm, contrasts = [], []
    for folder in sorted((config.path("snapshots") / "decompose").glob(f"*/{stage}")):
        verify_inventory(folder, read_json(folder / "manifest.json")["files"])
        run = read_json(folder / "decompose.json")
        results = without_retired(run["evaluation"])
        ref = results.pop("fp32_reference")
        ref_nll = np.array([d["nll"] for d in ref["doc_stats"]])
        tokens = np.array([d["tokens"] for d in ref["doc_stats"]], dtype=float)
        draws = _paired_draws(analysis, tokens)
        boot, point = {}, {}
        for key, score in results.items():
            if [d["tokens"] for d in score["doc_stats"]] != tokens.astype(int).tolist():
                raise ValueError(f"{key}: per-document token counts differ from FP32")
            diff = np.array([d["nll"] for d in score["doc_stats"]]) - ref_nll
            point[key] = diff.sum() / tokens.sum()
            boot[key] = diff[draws].sum(axis=1) / tokens[draws].sum(axis=1)
            harm.append(_harm_row(run["run_id"], key, score, point[key], *ends(boot[key])))
        for name, value, samples in _comparisons(results, point, boot):
            low, high = ends(samples)
            contrasts.append(dict(run_id=run["run_id"], contrast=name, point=value, low=low, high=high))
    return harm, contrasts


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/a3/source_harm.csv`` và ``source_contrasts.csv`` từ các lượt đã lưu."""
    harm, contrasts = analyze_sources(config)
    save_tables(config.path("results") / "a3", {"source_harm": harm, "source_contrasts": contrasts})
    return {"harm": harm}


def evaluate_sources(config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0") -> dict[str, Any]:
    """Chấm FP32 và mọi biến thể của ``run_specs`` trên WikiText-2; trọng số thay ngay trong bộ nhớ GPU."""
    import torch

    from src.gpu.checkpoint import Checkpoint
    from src.gpu.evaluator import ModelEvaluator, QwenModel, ReferenceCache
    from src.core.io import print_progress
    from src.gpu.matrix import EvaluationStage, no_grad_context

    eval_cfg = config["evaluation"]
    sinq = SinqSettings(**config["quantization"]["sinq"])
    stage = EvaluationStage(config, assets_root, assets_root)
    windows = stage.load_eval_windows(pilot=pilot)
    qwen = QwenModel(assets_root / "model", device=device)
    positions = int(config["decompose_run"].get("logits_positions_per_window", eval_cfg["logits_positions_per_window"]))
    evaluator = ModelEvaluator(model=qwen, windows=windows, cache=ReferenceCache(cache_dir=None),
                               logits_positions_per_window=positions)
    results: dict[str, Any] = {"fp32_reference": evaluator.evaluate(
        reference=True, label="fp32_ref", batch_size=int(eval_cfg["batch_size"]))}
    names = config.target_tensor_names()
    state = qwen.model.state_dict()
    backup = {name: state[name].detach().clone() for name in names}
    checkpoint = Checkpoint(assets_root / "model")
    jobs = [(bits, spec, kind) for spec in run_specs(config) for bits in spec["bits"] for kind in spec["kinds"]]
    for index, (bits, spec, kind) in enumerate(jobs, start=1):
        key = f'{spec["label"]}_int{bits}_{kind}'
        sse, total = 0.0, ErrorBreakdown.empty()
        with no_grad_context():
            for name, tensor in checkpoint.iter_tensors(names, device=device):
                values = tensor.to(torch.float64)
                variants, breakdown = source_variants(values, bits, spec["method"], spec["percentile"],
                                                      spec["group"], sinq)
                sse += float(((variants[kind] - values) ** 2).sum())
                total = total + breakdown
                state[name].copy_(variants[kind].to(state[name].dtype))
        score = stage._score_variant(evaluator, key)
        score.update(bits=bits, method=spec["label"], kind=kind, percentile=spec["percentile"], sse=sse,
                     mse=sse / total.n, breakdown=total.to_row())
        score["delta_ppl"] = score["ppl"] - results["fp32_reference"]["ppl"]
        results[key] = score
        print_progress(index, len(jobs), key, f"PPL={score['ppl']:.4f} | MSE={score['mse']:.3e}")
        with no_grad_context():
            for name, original in backup.items():
                state[name].copy_(original)
    return results
