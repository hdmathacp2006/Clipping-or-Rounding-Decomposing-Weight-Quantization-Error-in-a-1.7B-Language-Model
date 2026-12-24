"""Why does Group128 INT4 at P99.9 hurt the model more than P100 although its weight MSE is lower?

Protocol and predictions: ``report/giao_thuc_P999.md`` (committed before the runs). Three measurements:

* ``evaluate_jobs`` scores weight variants on WikiText-2. The controls change the step of the P100 grid
  by a fixed factor, or by the P99.9/P100 ratios of the same tensor shuffled between groups
  (``shuffled``): same distribution of step sizes, no link to the group's own largest weights.
* ``layer_errors`` replaces x ~ N(0, I) by the real layer inputs: with ``G = sum x x^T`` accumulated on the
  FP32 model, the output error of a weight error ``E`` is ``sum ||E x||^2 = tr(E G E^T)``.
* ``tensor_traits`` measures the traits of the decision table and the MSE of the four methods on all 196
  full tensors.

Run: ``modal run scripts/run_modal.py::mechanism --run-id <id> --stage pilot|full``; ``run_all.py``
replays ``data/saved_runs/mechanism/<id>/<stage>/``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.config import Config
from src.gpu_holdout import variant
from src.quantize import qmax_for_bits, quantize_groupwise
from src.scoring import spearman
from src.strategies import ThresholdRequest, build_all_strategies


def job_label(job: dict) -> str:
    kind = job["kind"]
    if kind in ("full", "clip_only", "round_unbounded"):
        return f"p{100 * job['percentile']:g}_{kind}"
    if kind == "factor":
        return f"p100_step_x{job['factor']:g}"
    if kind == "shuffled":
        return f"p{100 * job['percentile']:g}_shuffled_{job['seed']}"
    if kind == "exact_top":
        return f"p{100 * job['percentile']:g}_exact_top"
    if kind == "projection":
        return f"p{100 * job['percentile']:g}_only_{job['projection']}"
    if kind == "layer":
        return f"p{100 * job['percentile']:g}_only_{job['projection']}_L{job['layer']}"
    if kind == "except":
        where = "" if job["layer"] is None else f"_L{job['layer']}"
        return f"p{100 * job['percentile']:g}_except_{job['projection']}{where}"
    raise ValueError(f"Unknown job kind {kind}")


def job_groups(config: Config) -> dict[str, list[dict]]:
    """Jobs per container. Every group also scores FP32 and P100, so groups can be checked against each other."""
    m = config["mechanism"]
    p = float(m["percentile"])
    return {
        "step": [dict(kind="factor", factor=float(f)) for f in m["step_factors"]]
        + [dict(kind="exact_top", percentile=p)],
        "shuffle": [dict(kind="full", percentile=p)]
        + [dict(kind="shuffled", percentile=p, seed=int(s)) for s in m["shuffle_seeds"]],
        "projection": [dict(kind="projection", percentile=p, projection=name) for name in m["projections"]],
        "curve": [dict(kind="full", percentile=float(q)) for q in m["curve_percentiles"]]
        + [dict(kind=k, percentile=float(q)) for q in m["split_percentiles"] for k in ("clip_only", "round_unbounded")],
    }


def local_groups(config: Config) -> dict[str, list[dict]]:
    """Follow-up of the projection result (``--study local``): P99.9 in one layer of one projection at a time,
    and P99.9 everywhere except there. Protocol: section "Lượt định vị" of report/giao_thuc_P999.md."""
    m = config["mechanism"]
    p, name, parts = float(m["percentile"]), m["local_projection"], int(m["local_parts"])
    layers = range(int(config["model"]["layers"]))
    jobs = [dict(kind="except", percentile=p, projection=name, layer=layer) for layer in (None, m["local_suspect"])]
    jobs += [dict(kind="layer", percentile=p, projection=name, layer=layer) for layer in layers]
    return {f"local_{i}": jobs[i::parts] for i in range(parts)}


def group_thresholds(values: Any, percentile: float, group: int):
    """Clipping bound of each group (torch or NumPy), as used by the symmetric Group-G quantizer."""
    return quantize_groupwise(values, 4, group, percentile=percentile)[1] * qmax_for_bits(4)


def restored_for(job: dict, name: str, index: int, values: Any, bits: int, group: int) -> Any:
    """Restored weights of ``job`` for one tensor whose size is a multiple of ``group``."""
    kind = job["kind"]
    if kind in ("full", "clip_only", "round_unbounded"):
        return variant(values, bits, job["percentile"], group, kind)[0]
    if kind in ("projection", "layer", "except"):
        inside = f".{job['projection']}." in name and job.get("layer") in (None, int(name.split(".")[2]))
        percentile = job["percentile"] if inside != (kind == "except") else 1.0
        return variant(values, bits, percentile, group, "full")[0]
    if kind == "exact_top":
        restored = variant(values, bits, job["percentile"], group, "full")[0].reshape(-1, group)
        flat = values.reshape(-1, group)
        top = abs(flat).argmax(1)
        rows = np.arange(len(flat)) if isinstance(flat, np.ndarray) else _arange_like(top)
        restored[rows, top] = flat[rows, top]
        return restored.reshape(values.shape)
    peak = group_thresholds(values, 1.0, group)
    if kind == "factor":
        bounds = peak * job["factor"]
    elif kind == "shuffled":
        ratio = group_thresholds(values, job["percentile"], group) / peak
        order = np.random.default_rng([job["seed"], index]).permutation(len(peak))
        if not isinstance(values, np.ndarray):
            import torch

            order = torch.as_tensor(order, device=values.device)
        bounds = peak * ratio[order]
    else:
        raise ValueError(f"Unknown job kind {kind}")
    # Step = bound / 7 with codes limited to +-7: the largest weight still gets code 7 for factors near 1.
    return quantize_groupwise(values, bits, group, thresholds=bounds)[0].restored


def _arange_like(index):
    import torch

    return torch.arange(index.numel(), device=index.device)


def _load(config: Config, assets_root: Path, pilot: bool, device: str):
    import torch

    from src.checkpoint import Checkpoint
    from src.evaluator import QwenModel, WindowBuilder
    from src.matrix import EvaluationStage

    stage = EvaluationStage(config, assets_root, assets_root)
    batches = WindowBuilder.group_by_length(stage.load_eval_windows(pilot=pilot),
                                            int(config["mechanism"]["batch_size"]))
    names = config.target_tensor_names()
    checkpoint = Checkpoint(assets_root / "model")
    return torch, QwenModel(assets_root / "model", device=device), batches, names, checkpoint


def evaluate_jobs(config: Config, assets_root: Path, group_name: str, pilot: bool, device: str = "cuda:0") -> dict:
    """NLL per document of FP32, P100 and every job of ``group_name``."""
    import torch.nn.functional as F

    from src.io import print_progress

    torch, qwen, batches, names, checkpoint = _load(config, assets_root, pilot, device)
    bits, group = int(config["mechanism"]["bits"]), int(config["quantization"]["group_size"])

    def score() -> dict[str, Any]:
        nll: dict[int, float] = {}
        tokens: dict[int, int] = {}
        with torch.no_grad():
            for batch in batches:
                ids = torch.tensor([list(w.token_ids) for w in batch], dtype=torch.long, device=device)
                logits = qwen.model(input_ids=ids, use_cache=False).logits
                for row, w in enumerate(batch):
                    loss = F.cross_entropy(logits[row, w.scored_start - 1: -1].float(), ids[row, w.scored_start:],
                                           reduction="none").double().sum().item()
                    nll[w.doc_index] = nll.get(w.doc_index, 0.0) + loss
                    tokens[w.doc_index] = tokens.get(w.doc_index, 0) + len(w.token_ids) - w.scored_start
        total, count = sum(nll.values()), sum(tokens.values())
        return dict(ppl=float(np.exp(total / count)), total_nll=total, total_tokens=count,
                    doc_stats=[dict(doc_index=d, nll=nll[d], tokens=tokens[d]) for d in sorted(nll)])

    results = {"fp32_reference": score()}
    state = qwen.model.state_dict()
    plan = [dict(kind="full", percentile=1.0), *{**job_groups(config), **local_groups(config)}[group_name]]
    for number, job in enumerate(plan, start=1):
        sse, size = 0.0, 0
        with torch.no_grad():
            for index, (name, tensor) in enumerate(checkpoint.iter_tensors(names, device=device)):
                values = tensor.to(torch.float64)
                restored = restored_for(job, name, index, values, bits, group)
                sse += float(((restored - values) ** 2).sum())
                size += values.numel()
                state[name].copy_(restored.to(state[name].dtype))
        key = job_label(job)
        results[key] = dict(score(), job=job, bits=bits, mse=sse / size, n=size)
        print_progress(number, len(plan), key, f"PPL={results[key]['ppl']:.4f} | MSE={results[key]['mse']:.3e}")
    return results


def input_grams(torch, qwen, batches, names) -> dict[str, Any]:
    """``sum x x^T`` (float64) of the FP32 inputs of every target layer, over all positions of all windows.

    Layers fed by the same tensor (q/k/v, gate/up) share one matrix. The first position of each window is
    also kept apart, because its activations are far larger than the others.
    """
    modules = dict(qwen.model.named_modules())
    owner = {}
    for name in names:
        layer = name.removesuffix(".weight")
        block, projection = layer.rsplit(".", 1)
        shared = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}.get(projection, projection)
        owner[name] = f"{block}.{shared}"
    grams = {key: {} for key in set(owner.values())}

    def hook(key):
        def record(_module, inputs):
            x = inputs[0].detach()
            for part, rows in (("first", x[:, 0]), ("rest", x[:, 1:].reshape(-1, x.shape[-1]))):
                rows = rows.double()
                gram = rows.T @ rows
                grams[key][part] = grams[key][part] + gram if part in grams[key] else gram
        return record

    handles = [modules[key].register_forward_pre_hook(hook(key)) for key in grams]
    with torch.no_grad():
        for batch in batches:
            ids = torch.tensor([list(w.token_ids) for w in batch], dtype=torch.long, device=qwen.device)
            qwen.model.model(input_ids=ids, use_cache=False)
    for handle in handles:
        handle.remove()
    return {name: grams[key] for name, key in owner.items()}


def column_input_fit(column_std: np.ndarray, input_rms: np.ndarray) -> dict[str, float]:
    """Does a wide weight column meet small inputs? ``r2``: squared correlation of ``1 / std`` with the input size.

    The SINQ paper uses this link to explain why a column scale may cost little output error. ``slope`` is that of
    ``log rms`` on ``log std`` (-1: the product is constant), ``r2_log`` its R^2.
    """
    inverse, log_std, log_rms = 1 / column_std, np.log(column_std), np.log(input_rms)
    square = lambda a, b: float(np.corrcoef(a, b)[0, 1] ** 2)
    return dict(r2=square(inverse, input_rms), r2_log=square(log_std, log_rms), spearman=spearman(inverse, input_rms),
                slope=float(np.polyfit(log_std, log_rms, 1)[0]))


def layer_errors(config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0") -> dict:
    """Weight MSE and real-input output error of each error tensor, plus traits, for all 196 projections."""
    from src.decompose import source_variants
    from src.io import print_progress

    torch, qwen, batches, names, checkpoint = _load(config, assets_root, pilot, device)
    m, group = config["mechanism"], int(config["quantization"]["group_size"])
    bits, p = int(m["bits"]), float(m["percentile"])
    grams = input_grams(torch, qwen, batches, names)
    del qwen
    torch.cuda.empty_cache()
    strategies = build_all_strategies(config["quantization"])
    errors, traits, columns = [], [], []
    for index, (name, tensor) in enumerate(checkpoint.iter_tensors(names, device=device)):
        w = tensor.to(torch.float64)
        first, rest = grams[name]["first"], grams[name]["rest"]
        top = torch.topk(torch.diagonal(first + rest), int(m["top_dims"])).indices
        signal = {"first": float(((w @ first) * w).sum()), "rest": float(((w @ rest) * w).sum())}

        def record(label: str, error) -> None:
            on_top = error[:, top]
            errors.append(dict(
                tensor=name, variant=label, n=w.numel(), sse=float((error**2).sum()),
                sse_top_dims=float((on_top**2).sum()),
                out_first=float(((error @ first) * error).sum()), out_rest=float(((error @ rest) * error).sum()),
                out_rest_top_dims=float(((on_top @ rest[top][:, top]) * on_top).sum()),
                signal_first=signal["first"], signal_rest=signal["rest"], gain=float((error * w).sum() / (w * w).sum())))

        for job in [dict(kind="full", percentile=1.0),
                    *(dict(kind=k, percentile=p) for k in ("full", "clip_only", "round_unbounded")),
                    *(dict(kind="full", percentile=float(q)) for q in m["curve_percentiles"]),
                    *(dict(kind="factor", factor=float(f)) for f in m["step_factors"]),
                    dict(kind="exact_top", percentile=p),
                    *(dict(kind="shuffled", percentile=p, seed=int(s)) for s in m["shuffle_seeds"])]:
            record(job_label(job), w - restored_for(job, name, index, w, bits, group))
        for label, method in (("p99.75", "group"), ("sinq_p99.75", "sinq")):
            parts, _ = source_variants(w, bits, method, 0.9975, group, strategies["sinq128"].settings)
            for kind, restored in parts.items():
                record(f"{label}_{kind}_sources", w - restored)
        for label in ("minmax", "group128_asym", "sinq128"):
            for b in config["quantization"]["bits"]:
                record(f"{label}_int{b}", w - strategies[label].quantize(ThresholdRequest(w, b)).restored)

        columns.append(dict(tensor=name, **column_input_fit(w.std(0).cpu().numpy(),
                                                            torch.diagonal(rest).sqrt().cpu().numpy())))
        groups = w.reshape(-1, group)
        hi, lo, peak = groups.amax(1), groups.amin(1), float(w.abs().max())
        sigma = float(w.std(unbiased=False))
        off = ((hi + lo).abs() / (hi - lo))
        row = dict(tensor=name, n=w.numel(), sigma=sigma, max_abs_over_sigma=peak / sigma,
                   pG_ge_4sigma=float((w.abs() >= 4 * sigma).double().mean()) * group,
                   pG_ge_8sigma=float((w.abs() >= 8 * sigma).double().mean()) * group,
                   off_centre=float(off.median()), top_input_share=float(
                       torch.diagonal(first + rest)[top].sum() / torch.diagonal(first + rest).sum()))
        for b in config["quantization"]["bits"]:
            for method, strategy in strategies.items():
                row[f"mse_{method}_int{b}"] = strategy.quantize(ThresholdRequest(w, b)).breakdown.mse_total
        traits.append(row)
        print_progress(index + 1, len(names), name, "")
    return dict(errors=errors, traits=traits, columns=columns, windows=sum(map(len, batches)))
