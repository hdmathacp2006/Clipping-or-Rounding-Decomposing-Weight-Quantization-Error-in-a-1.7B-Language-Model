"""Phần GPU của ``report/du_doan_E4_E17.md``: E5 và E13, đo trong một lượt.

E5: Group128 INT4 ở P99,75 và P99,9, chấm FP32, chỉ cắt, chỉ làm tròn (cùng bước, lưới không cắt) và cắt rồi làm tròn;
``k(p) = (ΔNLL_c / MSE_c) / (ΔNLL_r / MSE_r)``. E13: ở P99,9 và P100, chạy song song một bản FP32 nên mọi vị trí đều vào
``R = sqrt(Σ||L - L0||² / Σ||L0||²)`` mà không phải nhớ khoảng 90 GB logits.

Chạy: ``modal run scripts/run_modal.py::study --name holdout --run-id <id> --stage pilot|full``. Bản lưu nằm ở
``data/saved_runs/holdout_gpu/<id>/<stage>/``; thí nghiệm ``holdout`` của ``run_all.py`` phát lại nó.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import Config
from src.core.io import print_progress, read_json, verify_inventory
from src.core.scoring import verdict
from src.gpu.decompose import quantize_group_with_bound
from src.quant.quantize import ErrorBreakdown, qmax_for_bits


KINDS = ("full", "clip_only", "round_unbounded")


def label(percentile: float, bits: int, kind: str) -> str:
    """Tên biến thể, ví dụ ``group128_p9975_int4_full``."""
    return f"group128_p{100 * percentile:g}_int{bits}_{kind}".replace(".", "")


def jobs(config: Config) -> list[tuple[float, str, bool]]:
    """``(phân vị, loại, có chạy song song FP32 không)`` của mọi biến thể trong lượt."""
    gpu = config["holdout"]["gpu"]
    k_points, l2_points = [float(p) for p in gpu["k_percentiles"]], [float(p) for p in gpu["l2_percentiles"]]
    plan = [(p, kind) for p in k_points for kind in KINDS] + [(p, "full") for p in l2_points if p not in k_points]
    return [(p, kind, kind == "full" and p in l2_points) for p, kind in plan]


def variant(values: Any, bits: int, percentile: float, group_size: int, kind: str):
    """Trọng số khôi phục của một biến thể và phân rã sai số của nó (NumPy hoặc PyTorch)."""
    result, bound = quantize_group_with_bound(values, bits, percentile, group_size)
    clipped = values.clip(-bound, bound)
    if kind == "full":
        return result.restored, result.breakdown
    if kind == "clip_only":
        return clipped, result.breakdown
    step = bound / qmax_for_bits(bits)
    safe = step + (step == 0)  # nhóm toàn 0 có bước 0 và vẫn bằng 0
    return (values / safe).round() * step, result.breakdown  # cùng bước, không giới hạn mã


def _add_logit_error(sums: dict, pred: Any, ref: Any, last: int) -> None:
    """Cộng ``||L − L0||²`` và ``||L0||²`` của một cửa sổ, trên mọi vị trí và riêng ``last`` vị trí cuối."""
    ref = ref.double()
    diff = pred.double() - ref
    err, norm = (diff * diff).sum(dim=-1), (ref * ref).sum(dim=-1)  # từng vị trí
    for part, e, n in (("all", err, norm), ("last", err[-last:], norm[-last:])):
        sums[f"err_{part}"] += e.sum().item()
        sums[f"ref_{part}"] += n.sum().item()
        sums[f"positions_{part}"] += e.numel()


def score_lockstep(name: str, work: Any, reference: Any, batches: list, last: int) -> dict[str, Any]:
    """NLL từng tài liệu của ``work``; có ``reference`` thì chạy song song bản FP32 để đo lệch logits ở mọi vị trí."""
    import torch
    import torch.nn.functional as F

    doc_nll: dict[int, float] = {}
    doc_tok: dict[int, int] = {}
    sums = dict(err_all=0.0, ref_all=0.0, err_last=0.0, ref_last=0.0, positions_all=0, positions_last=0)
    with torch.no_grad():
        for number, batch in enumerate(batches, start=1):
            ids = torch.tensor([list(w.token_ids) for w in batch], dtype=torch.long, device=work.device)
            logits = work.model(input_ids=ids, use_cache=False).logits
            ref_logits = reference.model(input_ids=ids, use_cache=False).logits if reference else None
            for row, w in enumerate(batch):
                pred = logits[row, w.scored_start - 1: -1].float()
                nll = F.cross_entropy(pred, ids[row, w.scored_start:], reduction="none").double().sum().item()
                doc_nll[w.doc_index] = doc_nll.get(w.doc_index, 0.0) + nll
                doc_tok[w.doc_index] = doc_tok.get(w.doc_index, 0) + len(w.token_ids) - w.scored_start
                if ref_logits is not None:
                    _add_logit_error(sums, pred, ref_logits[row, w.scored_start - 1: -1], last)
            print_progress(number, len(batches), name, "")
    total_nll, total_tok = sum(doc_nll.values()), sum(doc_tok.values())
    out = dict(ppl=float(np.exp(total_nll / total_tok)), total_nll=total_nll, total_tokens=total_tok,
               doc_stats=[{"doc_index": d, "nll": doc_nll[d], "tokens": doc_tok[d]} for d in sorted(doc_nll)])
    if reference:
        out.update(sums, r_all=float(np.sqrt(sums["err_all"] / sums["ref_all"])),
                   r_last=float(np.sqrt(sums["err_last"] / sums["ref_last"])))
    return out


def evaluate_holdout(config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0") -> dict[str, Any]:
    """Chấm FP32 và mọi biến thể của ``jobs(config)``; trả ``{tên biến thể: điểm}``."""
    import torch

    from src.gpu.checkpoint import Checkpoint
    from src.gpu.evaluator import QwenModel, WindowBuilder
    from src.gpu.matrix import EvaluationStage

    gpu = config["holdout"]["gpu"]
    bits, last, group = int(gpu["bits"]), int(gpu["logits_positions"]), int(config["quantization"]["group_size"])
    stage = EvaluationStage(config, assets_root, assets_root)
    batches = WindowBuilder.group_by_length(stage.load_eval_windows(pilot=pilot), int(gpu["batch_size"]))
    reference, work = (QwenModel(assets_root / "model", device=device) for _ in range(2))
    results = {"fp32_reference": score_lockstep("fp32_reference", work, None, batches, last)}
    names = config.target_tensor_names()
    state = work.model.state_dict()
    checkpoint = Checkpoint(assets_root / "model")
    plan = jobs(config)
    for index, (percentile, kind, lockstep) in enumerate(plan, start=1):
        key = label(percentile, bits, kind)
        sse, total = 0.0, ErrorBreakdown.empty()
        with torch.no_grad():
            for name, tensor in checkpoint.iter_tensors(names, device=device):
                values = tensor.to(torch.float64)
                restored, breakdown = variant(values, bits, percentile, group, kind)
                sse += float(((restored - values) ** 2).sum())
                total = total + breakdown
                state[name].copy_(restored.to(state[name].dtype))
        score = score_lockstep(key, work, reference if lockstep else None, batches, last)
        results[key] = dict(score, bits=bits, percentile=percentile, kind=kind, sse=sse, mse=sse / total.n, breakdown=total.to_row())
        print_progress(index, len(plan), key, f"PPL={results[key]['ppl']:.4f} | MSE={results[key]['mse']:.3e}")
    return results


class _PairedHarm:
    """ΔNLL/token so với FP32 của từng biến thể trong một lượt đã lưu, chung một bộ mẫu bootstrap tài liệu."""

    def __init__(self, results: dict, analysis: dict) -> None:
        """Lấy NLL và số token của FP32 rồi bốc sẵn chỉ số bootstrap."""
        documents = results["fp32_reference"]["doc_stats"]
        self.results = results
        self.reference = np.array([d["nll"] for d in documents])
        self.tokens = np.array([d["tokens"] for d in documents], dtype=float)
        self.alpha = (1 - analysis["confidence"]) / 2
        self.draws = np.random.default_rng(analysis["bootstrap_seed"]).integers(
            0, self.tokens.size, size=(analysis["bootstrap_samples"], self.tokens.size))

    def dnll(self, key: str) -> tuple[float, np.ndarray]:
        """``(giá trị, mẫu bootstrap)`` của ΔNLL/token."""
        documents, tokens = self.results[key]["doc_stats"], self.tokens
        if [d["tokens"] for d in documents] != tokens.astype(int).tolist():
            raise ValueError(f"{key}: per-document token counts differ from FP32")
        diff = np.array([d["nll"] for d in documents]) - self.reference
        return diff.sum() / tokens.sum(), diff[self.draws].sum(axis=1) / tokens[self.draws].sum(axis=1)

    def ci(self, samples: np.ndarray) -> list[float]:
        """Hai đầu khoảng percentile của ``samples``."""
        return [float(v) for v in np.quantile(samples, [self.alpha, 1 - self.alpha])]


def score_e5(config: Config, results: dict) -> tuple[list[dict], dict]:
    """E5: ``k = (ΔNLL cắt / MSE cắt) / (ΔNLL tròn / MSE tròn)`` ở hai ngưỡng, tỉ số giữa chúng và phán quyết."""
    gpu, criteria, paired = config["holdout"]["gpu"], config["holdout"]["criteria"]["e5"], _PairedHarm(results, config["analysis"])
    bits, ci = int(gpu["bits"]), paired.ci
    rows, k = [], {}
    for p in map(float, gpu["k_percentiles"]):
        (c_point, c_boot), (r_point, r_boot) = (paired.dnll(label(p, bits, kind)) for kind in ("clip_only", "round_unbounded"))
        m_c, m_r = (results[label(p, bits, kind)]["mse"] for kind in ("clip_only", "round_unbounded"))
        point, boot = (c_point / m_c) / (r_point / m_r), (c_boot / m_c) / (r_boot / m_r)
        k[p] = (point, boot, ci(r_boot))
        full_point, full_boot = paired.dnll(label(p, bits, "full"))
        rows.append(dict(experiment="E5", percentile=p, mse_clip=m_c, mse_round=m_r, dnll_clip=c_point,
                         dnll_clip_low=ci(c_boot)[0], dnll_clip_high=ci(c_boot)[1], dnll_round=r_point,
                         dnll_round_low=ci(r_boot)[0], dnll_round_high=ci(r_boot)[1], dnll_full=full_point,
                         dnll_full_low=ci(full_boot)[0], dnll_full_high=ci(full_boot)[1],
                         k=point, k_low=ci(boot)[0], k_high=ci(boot)[1]))
    low_p, high_p = map(float, gpu["k_percentiles"])
    ratio, ratio_boot = k[high_p][0] / k[low_p][0], k[high_p][1] / k[low_p][1]
    r_low, r_high = ci(ratio_boot)
    unstable = any(lo <= 0 <= hi for _, _, (lo, hi) in k.values()) or ci(k[low_p][1])[0] <= 0 <= ci(k[low_p][1])[1]
    low, high = criteria["ratio"]
    rows.append({**dict.fromkeys(rows[0], ""), **dict(experiment="E5", percentile="ratio", k=ratio, k_low=r_low, k_high=r_high)})
    return rows, dict(
        experiment="E5", owner="ThanhVien4",
        prediction=f"k(P99,9)/k(P99,75) trong [{low}; {high}], cận dưới CI ≥ {criteria['ci_low']}",
        measured=f"k(P99,75) {k[low_p][0]:.3g}, k(P99,9) {k[high_p][0]:.3g}, tỉ số {ratio:.3g} [{r_low:.3g}; {r_high:.3g}]",
        verdict="untested" if unstable else verdict(low <= ratio <= high and r_low >= criteria["ci_low"]))


def score_e13(config: Config, results: dict) -> tuple[list[dict], dict]:
    """E13: lệch logits tương đối ở 8 vị trí cuối so với mọi vị trí, và P100 so với P99,9."""
    gpu, bound = config["holdout"]["gpu"], config["holdout"]["criteria"]["e13"]["ratio_8_over_all"]
    p999, p100 = (float(p) for p in gpu["l2_percentiles"])
    l2 = {p: results[label(p, int(gpu["bits"]), "full")] for p in (p999, p100)}
    rows = [dict(experiment="E13", percentile=p, r_last=r["r_last"], r_all=r["r_all"], r_last_over_r_all=r["r_last"] / r["r_all"],
                 positions_all=r["positions_all"], positions_last=r["positions_last"], ppl=r["ppl"]) for p, r in l2.items()]
    share = l2[p999]["r_last"] / l2[p999]["r_all"]
    return rows, dict(
        experiment="E13", owner="ThanhVien1, ThanhVien3",
        prediction=f"R_8/R_all ≥ {bound} ở P99,9; R_all(P100) < R_all(P99,9)",
        measured=f"R_8/R_all {share:.3f} ở P99,9; R_all {l2[p100]['r_all']:.4f} (P100), {l2[p999]['r_all']:.4f} (P99,9)",
        verdict=verdict(share >= bound and l2[p100]["r_all"] < l2[p999]["r_all"]))


def gpu_tables(config: Config) -> tuple[dict[str, list[dict]], list[dict]]:
    """Đọc lại lượt GPU đã lưu của E5 và E13: hai bảng chi tiết và hai phán quyết; chưa có lượt nào thì trả rỗng."""
    folders = sorted((config.path("snapshots") / "holdout_gpu").glob("*/full"))
    if not folders:
        return {}, []
    verify_inventory(folders[-1], read_json(folders[-1] / "manifest.json")["files"])
    results = read_json(folders[-1] / "holdout.json")["evaluation"]
    (sources, e5), (positions, e13) = score_e5(config, results), score_e13(config, results)
    return {"e5_error_sources": sources, "e13_logit_positions": positions}, [e5, e13]
