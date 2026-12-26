"""Vì sao sai số đầu ra nhỏ hơn mà mô hình vẫn tệ hơn? Đo sai số theo hướng mà NLL nhạy.

Sai số đầu ra ``||E x||²`` coi mọi hướng như nhau. Khai triển NLL quanh trọng số gốc với ``δ = W' - W`` thì

    ΔNLL ≈ <∇L, δ>  +  ½ <δ, F δ> ,       F: ma trận Fisher của mô hình

Số hạng đầu dùng nhãn thật. Số hạng sau dùng nhãn bốc từ chính phân phối của mô hình: khi đó gradient của từng token có trung bình 0 và
độc lập với nhau, nên ``½ E[<g, δ>²]`` ước lượng không chệch ``½ <δ, F δ>``. Mỗi cửa sổ chỉ cần một số ``s = <Σ_t g_t x_tᵀ, δ>`` cho mỗi
ma trận và mỗi loại sai số. Cộng ``s`` của 196 ma trận trước khi bình phương thì có cả tương tác giữa các ma trận.

``δ`` được tách thành phần cắt và phần làm tròn nên hai nguồn so được với nhau.
Chạy: ``modal run scripts/run_modal.py::study --name sensitivity --run-id <id> --stage pilot|full``
Phụ trách: TV1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import Config
from src.core.io import print_progress
from src.gpu.decompose import source_variants
from src.quant.tv3_sinq import SinqSettings

LABELS = ("true", "sampled")


def columns(config: Config) -> list[dict]:
    """Các loại sai số được đo: phương án, phân vị, nguồn (``clip``, ``round``)."""
    return [dict(label=s["label"], method=s["method"], percentile=float(s["percentile"]), source=source)
            for s in config["sensitivity"]["variants"] for source in ("clip", "round")]


def weight_errors(config: Config, w: Any) -> Any:
    """``δ`` của mọi loại sai số trên một ma trận, dạng ``(số trọng số, số loại)``."""
    sinq, group = SinqSettings(**config["quantization"]["sinq"]), int(config["quantization"]["group_size"])
    stacked = []
    for s in config["sensitivity"]["variants"]:
        out, _ = source_variants(w, int(config["sensitivity"]["bits"]), s["method"], float(s["percentile"]), group, sinq)
        stacked += [out["clip_only"] - w, out["full"] - out["clip_only"]]
    if isinstance(w, np.ndarray):
        return np.stack([d.reshape(-1) for d in stacked], axis=1)
    import torch

    return torch.stack([d.reshape(-1) for d in stacked], dim=1)


def project(gradient: Any, inputs: Any, errors: Any) -> Any:
    """``<Σ_t g_t x_tᵀ, δ>`` của từng cửa sổ và từng loại sai số.

    ``gradient``: ``(cửa sổ, token, hàng)``; ``inputs``: ``(cửa sổ, token, cột)``; ``errors``: ``(hàng*cột, loại)``.
    """
    weight_gradient = gradient.swapaxes(1, 2) @ inputs
    return weight_gradient.reshape(len(weight_gradient), -1) @ errors


class Probe:
    """Bắt đầu vào và gradient đầu ra của mọi ma trận đích, đổi ngay thành các số ``s``."""

    def __init__(self, scorer: Any, errors: dict[int, Any]) -> None:
        """Gắn hook vào từng lớp; ``errors``: thứ tự ma trận → ``δ``."""
        self.torch, self.errors, self.scores, self.label = scorer.torch, errors, {}, "true"
        for index, name in enumerate(scorer.names):
            module = scorer.qwen.model.get_submodule(name.removesuffix(".weight"))
            module.register_forward_hook(self.watch(index))

    def watch(self, index: int) -> Any:
        """Hook của một ma trận."""
        def hook(_module: Any, inputs: tuple, output: Any) -> None:
            """Khi gradient về tới đầu ra thì chiếu nó lên ``δ``."""
            x = inputs[0].detach()
            output.register_hook(lambda g: self.scores[self.label].__setitem__(index, project(g, x, self.errors[index].float()).double()))
        return hook

    def collect(self, loss: Any, label: str, keep: bool) -> np.ndarray:
        """Lan truyền ngược một lần; trả ``(cửa sổ, ma trận, loại)``."""
        self.label, self.scores[label] = label, {}
        loss.backward(retain_graph=keep)
        found = self.scores[label]
        return self.torch.stack([found[i] for i in sorted(found)], dim=1).cpu().numpy()


def batch_scores(scorer: Any, probe: Probe, batch: list, generator: Any) -> dict[str, np.ndarray]:
    """Các số ``s`` của một lô, với nhãn thật rồi với nhãn bốc từ mô hình."""
    import torch.nn.functional as F

    torch = scorer.torch
    ids = torch.tensor([list(w.token_ids) for w in batch], dtype=torch.long, device=scorer.device)
    logits = scorer.qwen.model(input_ids=ids, use_cache=False).logits[:, :-1].float()
    scored = torch.zeros_like(ids[:, 1:], dtype=torch.bool)
    for row, w in enumerate(batch):
        scored[row, w.scored_start - 1:] = True
    with torch.no_grad():
        drawn = torch.multinomial(logits[scored].softmax(-1), 1, generator=generator)[:, 0]
    targets = {"true": ids[:, 1:][scored], "sampled": drawn}
    return {label: probe.collect(F.cross_entropy(logits[scored], targets[label], reduction="sum"), label, label == "true")
            for label in LABELS}


def summarise(scores: dict[str, list[np.ndarray]]) -> dict[str, Any]:
    """Số cho từng ma trận (đã cộng qua cửa sổ) và số cho từng cửa sổ (đã cộng qua ma trận).

    ``moments[l][a][b] = Σ_cửa sổ s_a s_b`` với nhãn bốc: từ đó tính được số hạng bậc hai của mọi tổng ``clip + round``.
    """
    true, sampled = (np.concatenate(scores[label]) for label in LABELS)
    return dict(first=true.sum(0).tolist(), moments=np.einsum("wla,wlb->lab", sampled, sampled).tolist(),
                window_true=true.sum(1).tolist(), window_sampled=sampled.sum(1).tolist())


def parts(_config: Config) -> list[str]:
    """Một container là đủ."""
    return ["sensitivity"]


def run_part(config: Config, assets_root: Path, _part: str, pilot: bool) -> dict[str, Any]:
    """Một lượt xuôi và hai lượt ngược trên mọi cửa sổ."""
    from src.gpu.evaluator import WindowBuilder
    from src.gpu.scorer import Scorer

    scorer, s = Scorer(config, assets_root, pilot), config["sensitivity"]
    torch = scorer.torch
    errors = {index: weight_errors(config, w).to(torch.bfloat16) for index, _, w in scorer.weights()}
    scorer.qwen.model.requires_grad_(False)
    scorer.qwen.model.enable_input_require_grads()
    probe, generator = Probe(scorer, errors), torch.Generator(scorer.device).manual_seed(int(s["label_seed"]))
    windows = [w for batch in scorer.batches for w in batch]
    batches, scores = WindowBuilder.group_by_length(windows, int(s["batch_size"])), {label: [] for label in LABELS}
    for number, batch in enumerate(batches, start=1):
        for label, values in batch_scores(scorer, probe, batch, generator).items():
            scores[label].append(values)
        if number % 50 == 0 or number == len(batches):
            print_progress(number, len(batches), "sensitivity", f"{number} lô")
    order = [w for batch in batches for w in batch]
    return dict(columns=columns(config), tensors=list(scorer.names), documents=[w.doc_index for w in order],
                tokens=[len(w.token_ids) - w.scored_start for w in order], **summarise(scores))
