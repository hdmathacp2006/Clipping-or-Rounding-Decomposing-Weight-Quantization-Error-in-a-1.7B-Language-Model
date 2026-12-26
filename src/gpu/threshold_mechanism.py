"""Vì sao Group128 INT4 ở P99,9 hại mô hình hơn P100, dù MSE trọng số thấp hơn?

Giao thức và dự đoán: ``report/giao_thuc_P999.md``, commit trước khi chạy. Có ba phép đo:

* ``evaluate_jobs`` chấm các biến thể trọng số trên WikiText-2. Đối chứng đổi bước của lưới P100 theo một hệ số cố định, hoặc
  theo tỉ số P99,9/P100 của chính tensor đó nhưng xáo giữa các nhóm (``shuffled``): cùng phân bố bước, mất liên hệ với trọng số
  lớn của nhóm.
* ``layer_errors`` dùng đầu vào thật thay cho x ~ N(0, I): với ``G = Σ x xᵀ`` tích lũy trên mô hình FP32, sai số đầu ra của
  sai số trọng số ``E`` là ``Σ ||E x||² = tr(E G Eᵀ)``.
* ``tensor_traits`` đo các đặc tính của bảng quyết định và MSE của bốn phương án trên 196 ma trận đầy đủ.

Chạy: ``modal run scripts/run_modal.py::study --name mechanism --run-id <id> --stage pilot|full``; ``run_all.py`` phát lại
``data/saved_runs/mechanism/<id>/<stage>/``.
Phụ trách: TV4.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import Config
from src.core.scoring import spearman
from src.gpu.gpu_holdout import variant
from src.gpu.scorer import Scorer
from src.quant.quantize import qmax_for_bits, quantize_groupwise
from src.quant.strategies import build_all_strategies
from src.quant.strategy import ThresholdRequest


def job_label(job: dict) -> str:
    """Tên biến thể của một mục trong kế hoạch chạy."""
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
    """Các việc của từng container. Nhóm nào cũng chấm FP32 và P100 để kiểm tra chéo giữa các container."""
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
    """Ngưỡng cắt của từng nhóm, giống hệt bản lượng tử đối xứng đang dùng (torch hoặc NumPy)."""
    return quantize_groupwise(values, 4, group, percentile=percentile)[1] * qmax_for_bits(4)


def restored_for(job: dict, name: str, index: int, values: Any, bits: int, group: int) -> Any:
    """Trọng số khôi phục của một biến thể trên một tensor có số phần tử chia hết cho ``group``."""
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
    # Bước = ngưỡng / 7 và mã giới hạn ở ±7: với hệ số gần 1, trọng số lớn nhất vẫn nhận mã 7.
    return quantize_groupwise(values, bits, group, thresholds=bounds)[0].restored


def _arange_like(index):
    """Chỉ số 0, 1, 2... cùng kiểu và cùng thiết bị với ``index``."""
    import torch

    return torch.arange(index.numel(), device=index.device)


def evaluate_jobs(config: Config, assets_root: Path, group_name: str, pilot: bool, device: str = "cuda:0") -> dict:
    """NLL từng tài liệu của FP32, P100 và mọi biến thể trong ``group_name``."""
    bits, group = int(config["mechanism"]["bits"]), int(config["quantization"]["group_size"])
    plan = [dict(kind="full", percentile=1.0), *{**job_groups(config), **local_groups(config)}[group_name]]
    restore = lambda job: lambda index, name, values: restored_for(job, name, index, values, bits, group)
    results = Scorer(config, assets_root, pilot, device).measure({job_label(job): restore(job) for job in plan})
    for job in plan:
        results[job_label(job)].update(job=job, bits=bits)
    return results


def input_grams(torch, qwen, batches, names) -> dict[str, Any]:
    """``Σ x xᵀ`` (FP64) của đầu vào FP32 ở mọi tầng đích, trên mọi vị trí của mọi cửa sổ.

    Các tầng nhận cùng một đầu vào (q/k/v, gate/up) dùng chung một ma trận. Vị trí đầu của mỗi cửa sổ được cộng riêng, vì kích hoạt
    ở đó lớn hơn hẳn các vị trí khác.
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
        """Hàm móc cộng đầu vào của tầng ``key`` vào ma trận của nó."""
        def record(_module, inputs):
            """Được PyTorch gọi ngay trước mỗi lượt forward của tầng."""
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
    """Cột trọng số σ lớn có gặp đầu vào nhỏ không?

    ``r2``: bình phương tương quan của ``1 / σ`` với cỡ đầu vào; bài SINQ dùng liên hệ này để giải thích vì sao scale cột ít làm hại
    đầu ra. ``slope``: độ dốc của ``log rms`` theo ``log σ`` (-1 nghĩa là tích không đổi), ``r2_log`` là R² của nó.
    """
    inverse, log_std, log_rms = 1 / column_std, np.log(column_std), np.log(input_rms)
    square = lambda a, b: float(np.corrcoef(a, b)[0, 1] ** 2)
    return dict(r2=square(inverse, input_rms), r2_log=square(log_std, log_rms), spearman=spearman(inverse, input_rms),
                slope=float(np.polyfit(log_std, log_rms, 1)[0]))


def tensor_trait_row(config: Config, name: str, w: Any, gram: Any, top: Any, strategies: dict) -> dict:
    """Đặc tính của một ma trận (σ, mật độ ngoại lai, độ lệch tâm, phần đầu vào ở ``top`` chiều) và MSE của bốn phương án."""
    import torch

    group = int(config["quantization"]["group_size"])
    groups = w.reshape(-1, group)
    hi, lo, peak = groups.amax(1), groups.amin(1), float(w.abs().max())
    sigma = float(w.std(unbiased=False))
    off = ((hi + lo).abs() / (hi - lo))
    row = dict(tensor=name, n=w.numel(), sigma=sigma, max_abs_over_sigma=peak / sigma,
               pG_ge_4sigma=float((w.abs() >= 4 * sigma).double().mean()) * group,
               pG_ge_8sigma=float((w.abs() >= 8 * sigma).double().mean()) * group,
               off_centre=float(off.median()), top_input_share=float(
                   torch.diagonal(gram)[top].sum() / torch.diagonal(gram).sum()))
    for b in config["quantization"]["bits"]:
        for method, strategy in strategies.items():
            row[f"mse_{method}_int{b}"] = strategy.quantize(ThresholdRequest(w, b)).breakdown.mse_total
    return row


def layer_errors(config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0") -> dict:
    """MSE trọng số, sai số đầu ra với đầu vào thật, và đặc tính của cả 196 ma trận."""
    from src.gpu.decompose import source_variants
    from src.core.io import print_progress

    scorer = Scorer(config, assets_root, pilot, device)
    torch, batches, names, checkpoint = scorer.torch, scorer.batches, scorer.names, scorer.checkpoint
    m, group = config["mechanism"], int(config["quantization"]["group_size"])
    bits, p = int(m["bits"]), float(m["percentile"])
    grams = input_grams(torch, scorer.qwen, batches, names)
    del scorer
    torch.cuda.empty_cache()
    strategies = build_all_strategies(config["quantization"])
    errors, traits, columns = [], [], []
    for index, (name, tensor) in enumerate(checkpoint.iter_tensors(names, device=device)):
        w = tensor.to(torch.float64)
        first, rest = grams[name]["first"], grams[name]["rest"]
        top = torch.topk(torch.diagonal(first + rest), int(m["top_dims"])).indices
        signal = {"first": float(((w @ first) * w).sum()), "rest": float(((w @ rest) * w).sum())}

        def record(label: str, error) -> None:
            """Ghi MSE và sai số đầu ra của một ma trận sai số."""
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
        traits.append(tensor_trait_row(config, name, w, first + rest, top, strategies))
        print_progress(index + 1, len(names), name, "")
    return dict(errors=errors, traits=traits, columns=columns, windows=sum(map(len, batches)))
