"""Clip-only and round-only weight variants for measuring each error source on the model.

With ``e_clip = w - clamp(w)`` and ``e_round = clamp(w) - restored`` (the decomposition of
``src.quantize``), the full quantizer applies ``e_clip + e_round``. The two single-source
variants apply exactly one of them:

    clip_only  = clamp(w)                    -> SSE == sum_clip
    round_only = w - clamp(w) + restored     -> SSE == sum_round (zero on clipped weights)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.config import Config
from src.history import without_retired
from src.ops import is_torch_tensor
from src.quantize import (ErrorBreakdown, QuantResult, qmax_for_bits, quantize_groupwise, quantize_groupwise_asym,
                          quantize_tensor)
from src.tv3_sinq import SinqSettings, quantize_sinq

KINDS = ("full", "clip_only", "round_only")


def run_specs(config: Config) -> list[dict[str, Any]]:
    """Variants of the next run, from ``config["decompose_run"]``: label, method, percentile, group, bits, kinds."""
    run = config["decompose_run"]
    return [dict(label=s["label"], method=s["method"], percentile=float(s.get("percentile", 1.0)),
                 group=int(s.get("group", config["quantization"]["group_size"])),
                 bits=tuple(s.get("bits", run["bits"])), kinds=tuple(s.get("kinds", ("full",)))) for s in run["specs"]]


def quantize_group_with_bound(values: Any, bits: int, percentile: float, group_size: int) -> tuple[QuantResult, Any]:
    """Symmetric group quantizer and its clipping bound per element."""
    result, scales = quantize_groupwise(values, bits, group_size, percentile=percentile)
    bounds = scales * qmax_for_bits(bits)
    if is_torch_tensor(values):
        return result, bounds.repeat_interleave(group_size)[: values.numel()].reshape(values.shape)
    return result, np.repeat(bounds, group_size)[: values.size].reshape(values.shape)


def clamp_to_codes(values: Any, bits: int, group_size: int, scales: Any, zero_points: Any, columns: Any = 1.0) -> Any:
    """Weights limited to what codes ``0 .. 2^b - 1`` can reach: ``(code - z) * scale * column`` per element."""
    if is_torch_tensor(values):
        spread = lambda x: x.to(values.dtype).repeat_interleave(group_size).reshape(values.shape)
    else:
        spread = lambda x: np.repeat(np.asarray(x, dtype=np.float64), group_size).reshape(values.shape)
    step, zero = spread(scales) * columns, spread(zero_points)
    return values.clip(-zero * step, ((1 << bits) - 1 - zero) * step)


def source_variants(values: Any, bits: int, method: str, percentile: float = 1.0, group_size: int = 128,
                    sinq: SinqSettings = SinqSettings()) -> tuple[dict[str, Any], ErrorBreakdown]:
    """Return ``{"full", "clip_only", "round_only"}`` restored weights and the error breakdown.

    ``method``: ``minmax``, ``group`` (symmetric), ``group_asym`` or ``sinq`` (2-D weights whose columns are groups).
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


def analyze_sources(config: Config, stage: str = "full") -> tuple[list[dict], list[dict]]:
    """Replay verified ``decompose`` snapshots: harm per source and paired document-bootstrap CIs.

    ``dnll`` is the per-token NLL increase over FP32; ``k = dnll / MSE``. One set of document
    resamples is shared by every variant, so ratios and differences keep their pairing.
    """
    from src.io import read_json, verify_inventory

    analysis = config["analysis"]
    alpha = (1 - analysis["confidence"]) / 2
    harm, contrasts = [], []
    for folder in sorted((config.path("snapshots") / "decompose").glob(f"*/{stage}")):
        verify_inventory(folder, read_json(folder / "manifest.json")["files"])
        run = read_json(folder / "decompose.json")
        results = without_retired(run["evaluation"])
        ref = results.pop("fp32_reference")
        ref_nll = np.array([d["nll"] for d in ref["doc_stats"]])
        tokens = np.array([d["tokens"] for d in ref["doc_stats"]], dtype=float)
        rng = np.random.default_rng(analysis["bootstrap_seed"])
        draws = rng.integers(0, tokens.size, size=(analysis["bootstrap_samples"], tokens.size))
        boot, point = {}, {}
        for key, score in results.items():
            if [d["tokens"] for d in score["doc_stats"]] != tokens.astype(int).tolist():
                raise ValueError(f"{key}: per-document token counts differ from FP32")
            diff = np.array([d["nll"] for d in score["doc_stats"]]) - ref_nll
            point[key] = diff.sum() / tokens.sum()
            boot[key] = diff[draws].sum(axis=1) / tokens[draws].sum(axis=1)
            low, high = np.quantile(boot[key], [alpha, 1 - alpha])
            harm.append(dict(run_id=run["run_id"], variant=key, method=score["method"], bits=score["bits"],
                             kind=score["kind"], n=score["breakdown"]["n"], ppl=score["ppl"], delta_ppl=score["delta_ppl"],
                             mse=score["mse"], mse_clip=score["breakdown"]["mse_clip"],
                             mse_round=score["breakdown"]["mse_round"], dnll=point[key],
                             dnll_low=low, dnll_high=high, k=point[key] / score["mse"] if score["mse"] else "",
                             percentile=score.get("percentile", ""),
                             logits_relative_l2=score.get("logits_relative_l2", ""), logits_kl=score.get("logits_kl", ""),
                             logits_positions=score.get("logits_positions", "")))

        def contrast(name: str, value, samples) -> None:
            low, high = np.quantile(samples, [alpha, 1 - alpha])
            contrasts.append(dict(run_id=run["run_id"], contrast=name, point=value, low=low, high=high))

        for bits in (4, 8):
            for label in ("group128_p9975", "sinq128_p9975"):
                clip, rnd = f"{label}_int{bits}_clip_only", f"{label}_int{bits}_round_only"
                full = f"{label}_int{bits}_full"
                if not {clip, rnd, full} <= set(results):
                    continue
                m_clip, m_round = results[clip]["mse"], results[rnd]["mse"]
                contrast(f"{label} INT{bits}: k_clip/k_round", (point[clip] / m_clip) / (point[rnd] / m_round),
                         (boot[clip] / m_clip) / (boot[rnd] / m_round))
                contrast(f"{label} INT{bits}: dnll(full) - dnll(clip) - dnll(round)",
                         point[full] - point[clip] - point[rnd], boot[full] - boot[clip] - boot[rnd])
            pair = [f"{name}_int{bits}_full" for name in ("group64_asym", "sinq64")]  # the paper's group size
            if set(pair) <= set(results):
                contrast(f"INT{bits}: dnll(SINQ64) - dnll(Group64Asym)", point[pair[1]] - point[pair[0]],
                         boot[pair[1]] - boot[pair[0]])
            p100 = f"group128_p100_int{bits}_full"
            for key in sorted(results):
                score = results[key]
                if key == p100 or p100 not in results or score["bits"] != bits or score["kind"] != "full" \
                        or not score["method"].startswith("group128_p"):
                    continue
                name = {"group128_p9975": "P99.75"}.get(score["method"], f'P{100 * score["percentile"]:g}')
                contrast(f"Group128 INT{bits}: dnll({name}) - dnll(P100)", point[key] - point[p100],
                         boot[key] - boot[p100])
    return harm, contrasts


def evaluate_sources(config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0") -> dict[str, Any]:
    """Score FP32 and every variant of ``run_specs`` on WikiText-2 with in-memory weights."""
    import torch

    from src.checkpoint import Checkpoint
    from src.evaluator import ModelEvaluator, QwenModel, ReferenceCache
    from src.io import print_progress
    from src.matrix import EvaluationStage, no_grad_context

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
