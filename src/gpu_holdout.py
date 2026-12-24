"""GPU part of the predictions in ``report/du_doan_E4_E17.md``: E5 (relative harm k across thresholds) and E13
(logit L2 on the last 8 scored positions vs every scored position), measured in one run.

E5, Group128 INT4 at P99.75 and P99.9: FP32, clip only, round only on the unclamped grid of the same
step, and clip then round; ``k(p) = (dNLL_c / MSE_c) / (dNLL_r / MSE_r)``. E13 adds P100 and scores
P99.9 and P100 against an FP32 copy run in lockstep, so every scored position enters
``R = sqrt(sum ||L - L0||^2 / sum ||L0||^2)`` without caching ~90 GB of reference logits.

Run: ``modal run scripts/run_modal.py::holdout --run-id <id> --stage pilot|full``; the snapshot goes to
``data/saved_runs/holdout_gpu/<id>/<stage>/`` and ``run_all.py`` replays it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.config import Config
from src.decompose import quantize_group_with_bound
from src.quantize import qmax_for_bits

KINDS = ("full", "clip_only", "round_unbounded")


def label(percentile: float, bits: int, kind: str) -> str:
    return f"group128_p{100 * percentile:g}_int{bits}_{kind}".replace(".", "")


def jobs(config: Config) -> list[tuple[float, str, bool]]:
    """``(percentile, kind, lockstep_l2)`` for every variant of the run."""
    gpu = config["holdout"]["gpu"]
    k_points, l2_points = [float(p) for p in gpu["k_percentiles"]], [float(p) for p in gpu["l2_percentiles"]]
    plan = [(p, kind) for p in k_points for kind in KINDS] + [(p, "full") for p in l2_points if p not in k_points]
    return [(p, kind, kind == "full" and p in l2_points) for p, kind in plan]


def variant(values: Any, bits: int, percentile: float, group_size: int, kind: str):
    """Restored weights of one variant and its quantizer breakdown (NumPy or PyTorch)."""
    result, bound = quantize_group_with_bound(values, bits, percentile, group_size)
    clipped = values.clip(-bound, bound)
    if kind == "full":
        return result.restored, result.breakdown
    if kind == "clip_only":
        return clipped, result.breakdown
    step = bound / qmax_for_bits(bits)
    safe = step + (step == 0)  # an all-zero group has step 0 and stays 0
    return (values / safe).round() * step, result.breakdown  # same step, no code limit


def evaluate_holdout(config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0") -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from src.checkpoint import Checkpoint
    from src.evaluator import QwenModel, WindowBuilder
    from src.io import print_progress
    from src.matrix import EvaluationStage, no_grad_context
    from src.quantize import ErrorBreakdown

    gpu = config["holdout"]["gpu"]
    bits, last, group = int(gpu["bits"]), int(gpu["logits_positions"]), int(config["quantization"]["group_size"])
    stage = EvaluationStage(config, assets_root, assets_root)
    batches = WindowBuilder.group_by_length(stage.load_eval_windows(pilot=pilot), int(gpu["batch_size"]))
    reference = QwenModel(assets_root / "model", device=device)
    work = QwenModel(assets_root / "model", device=device)

    def score(name: str, lockstep: bool) -> dict[str, Any]:
        doc_nll: dict[int, float] = {}
        doc_tok: dict[int, int] = {}
        sums = dict(err_all=0.0, ref_all=0.0, err_last=0.0, ref_last=0.0, positions_all=0, positions_last=0)
        with torch.no_grad():
            for batch in batches:
                ids = torch.tensor([list(w.token_ids) for w in batch], dtype=torch.long, device=device)
                logits = work.model(input_ids=ids, use_cache=False).logits
                ref_logits = reference.model(input_ids=ids, use_cache=False).logits if lockstep else None
                for row, w in enumerate(batch):
                    pred = logits[row, w.scored_start - 1: -1].float()
                    nll = F.cross_entropy(pred, ids[row, w.scored_start:], reduction="none").double().sum().item()
                    doc_nll[w.doc_index] = doc_nll.get(w.doc_index, 0.0) + nll
                    doc_tok[w.doc_index] = doc_tok.get(w.doc_index, 0) + len(w.token_ids) - w.scored_start
                    if ref_logits is None:
                        continue
                    ref = ref_logits[row, w.scored_start - 1: -1].double()
                    diff = pred.double() - ref
                    err, norm = (diff * diff).sum(dim=-1), (ref * ref).sum(dim=-1)  # per position
                    sums["err_all"] += err.sum().item()
                    sums["ref_all"] += norm.sum().item()
                    sums["err_last"] += err[-last:].sum().item()
                    sums["ref_last"] += norm[-last:].sum().item()
                    sums["positions_all"] += err.numel()
                    sums["positions_last"] += min(last, err.numel())
                print_progress(batches.index(batch) + 1, len(batches), name, "")
        total_nll, total_tok = sum(doc_nll.values()), sum(doc_tok.values())
        out = dict(ppl=float(np.exp(total_nll / total_tok)), total_nll=total_nll, total_tokens=total_tok,
                   doc_stats=[{"doc_index": d, "nll": doc_nll[d], "tokens": doc_tok[d]} for d in sorted(doc_nll)])
        if lockstep:
            out.update(sums, r_all=float(np.sqrt(sums["err_all"] / sums["ref_all"])),
                       r_last=float(np.sqrt(sums["err_last"] / sums["ref_last"])))
        return out

    results = {"fp32_reference": score("fp32_reference", False)}
    names = config.target_tensor_names()
    state = work.model.state_dict()
    checkpoint = Checkpoint(assets_root / "model")
    plan = jobs(config)
    for index, (percentile, kind, lockstep) in enumerate(plan, start=1):
        key = label(percentile, bits, kind)
        sse, total = 0.0, ErrorBreakdown.empty()
        with no_grad_context():
            for name, tensor in checkpoint.iter_tensors(names, device=device):
                values = tensor.to(torch.float64)
                restored, breakdown = variant(values, bits, percentile, group, kind)
                sse += float(((restored - values) ** 2).sum())
                total = total + breakdown
                state[name].copy_(restored.to(state[name].dtype))
        results[key] = dict(score(key, lockstep), bits=bits, percentile=percentile, kind=kind, sse=sse,
                            mse=sse / total.n, breakdown=total.to_row())
        print_progress(index, len(plan), key, f"PPL={results[key]['ppl']:.4f} | MSE={results[key]['mse']:.3e}")
    return results


def gpu_tables(config: Config) -> tuple[dict[str, list[dict]], list[dict]]:
    """Replay the verified holdout GPU snapshot: E5 and E13 detail tables and verdicts (empty if absent)."""
    from src.io import read_json, verify_inventory

    folders = sorted((config.path("snapshots") / "holdout_gpu").glob("*/full"))
    if not folders:
        return {}, []
    folder = folders[-1]
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    run = read_json(folder / "holdout.json")
    results, gpu = run["evaluation"], config["holdout"]["gpu"]
    criteria, analysis = config["holdout"]["criteria"], config["analysis"]
    bits = int(gpu["bits"])
    ref = np.array([d["nll"] for d in results["fp32_reference"]["doc_stats"]])
    tokens = np.array([d["tokens"] for d in results["fp32_reference"]["doc_stats"]], dtype=float)
    draws = np.random.default_rng(analysis["bootstrap_seed"]).integers(
        0, tokens.size, size=(analysis["bootstrap_samples"], tokens.size))  # one set of resamples for every variant
    alpha = (1 - analysis["confidence"]) / 2

    def dnll(key):
        if [d["tokens"] for d in results[key]["doc_stats"]] != tokens.astype(int).tolist():
            raise ValueError(f"{key}: per-document token counts differ from FP32")
        diff = np.array([d["nll"] for d in results[key]["doc_stats"]]) - ref
        return diff.sum() / tokens.sum(), diff[draws].sum(axis=1) / tokens[draws].sum(axis=1)

    def ci(samples):
        return [float(v) for v in np.quantile(samples, [alpha, 1 - alpha])]

    rows, k = [], {}
    for p in map(float, gpu["k_percentiles"]):
        (c_point, c_boot), (r_point, r_boot) = (dnll(label(p, bits, kind)) for kind in ("clip_only", "round_unbounded"))
        m_c, m_r = results[label(p, bits, "clip_only")]["mse"], results[label(p, bits, "round_unbounded")]["mse"]
        point, boot = (c_point / m_c) / (r_point / m_r), (c_boot / m_c) / (r_boot / m_r)
        k[p] = (point, boot, ci(r_boot))
        full_point, full_boot = dnll(label(p, bits, "full"))
        rows.append(dict(experiment="E5", percentile=p, mse_clip=m_c, mse_round=m_r, dnll_clip=c_point,
                         dnll_clip_low=ci(c_boot)[0], dnll_clip_high=ci(c_boot)[1], dnll_round=r_point,
                         dnll_round_low=ci(r_boot)[0], dnll_round_high=ci(r_boot)[1], dnll_full=full_point,
                         dnll_full_low=ci(full_boot)[0], dnll_full_high=ci(full_boot)[1],
                         k=point, k_low=ci(boot)[0], k_high=ci(boot)[1]))
    low_p, high_p = map(float, gpu["k_percentiles"])
    ratio, ratio_boot = k[high_p][0] / k[low_p][0], k[high_p][1] / k[low_p][1]
    r_low, r_high = ci(ratio_boot)
    unstable = any(lo <= 0 <= hi for _, _, (lo, hi) in k.values()) or ci(k[low_p][1])[0] <= 0 <= ci(k[low_p][1])[1]
    band = criteria["e5"]["ratio"]
    e5 = dict(experiment="E5", owner="ThanhVien4",
              prediction=f"k(P99,9)/k(P99,75) trong [{band[0]}; {band[1]}], cận dưới CI ≥ {criteria['e5']['ci_low']}",
              measured=f"k(P99,75) {k[low_p][0]:.3g}, k(P99,9) {k[high_p][0]:.3g}, tỉ số {ratio:.3g} "
                       f"[{r_low:.3g}; {r_high:.3g}]",
              verdict="untested" if unstable else
              ("correct" if band[0] <= ratio <= band[1] and r_low >= criteria["e5"]["ci_low"] else "wrong"))
    rows.append({**dict.fromkeys(rows[0], ""), **dict(experiment="E5", percentile="ratio", k=ratio, k_low=r_low, k_high=r_high)})
    l2 = {p: results[label(p, bits, "full")] for p in map(float, gpu["l2_percentiles"])}
    p999, p100 = (float(p) for p in gpu["l2_percentiles"])
    positions = []
    for p, r in l2.items():
        positions.append(dict(experiment="E13", percentile=p, r_last=r["r_last"], r_all=r["r_all"],
                         r_last_over_r_all=r["r_last"] / r["r_all"], positions_all=r["positions_all"],
                         positions_last=r["positions_last"], ppl=r["ppl"]))
    share = l2[p999]["r_last"] / l2[p999]["r_all"]
    e13 = dict(experiment="E13", owner="ThanhVien1, ThanhVien3",
               prediction=f"R_8/R_all ≥ {criteria['e13']['ratio_8_over_all']} ở P99,9; R_all(P100) < R_all(P99,9)",
               measured=f"R_8/R_all {share:.3f} ở P99,9; R_all {l2[p100]['r_all']:.4f} (P100), "
                        f"{l2[p999]['r_all']:.4f} (P99,9)",
               verdict="correct" if share >= criteria["e13"]["ratio_8_over_all"]
               and l2[p100]["r_all"] < l2[p999]["r_all"] else "wrong")
    return {"e5_error_sources": rows, "e13_logit_positions": positions}, [e5, e13]
