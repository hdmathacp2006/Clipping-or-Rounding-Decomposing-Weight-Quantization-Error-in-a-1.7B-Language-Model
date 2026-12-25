"""Khung chung của mọi thí nghiệm GPU: nạp mô hình, thay trọng số ngay trong bộ nhớ rồi chấm lại NLL.

Mỗi thí nghiệm chỉ cần viết hàm ``restore(index, name, w)`` trả trọng số khôi phục của một ma trận; ``Scorer.measure`` lo phần còn lại,
nên mọi thí nghiệm dùng cùng tài liệu, cùng cửa sổ và cùng cách tính NLL.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.core.config import Config
from src.core.io import print_progress

LOGIT_ROWS = 16384  # mỗi lần tính logits cho chừng này token, để logits không chiếm quá 10 GB


def check_reference(score: dict[str, Any], expected: dict[str, Any]) -> None:
    """Dừng nếu NLL FP32 của một tài liệu lệch bản lưu quá 1e-6 (tương đối): các biến thể đo sau đó sẽ không so được."""
    here, saved = ({d["doc_index"]: d["nll"] for d in s["doc_stats"]} for s in (score, expected))
    if here.keys() != saved.keys():
        raise ValueError("FP32 reference covers other documents than the saved run")
    worst = max(abs(here[d] - saved[d]) / saved[d] for d in saved)
    if worst > 1e-6:
        raise ValueError(f"FP32 reference differs from the saved run by {worst:.2e}")
    print(f"FP32 matches the saved run: largest relative gap {worst:.1e}", flush=True)


class Scorer:
    """Qwen3-1.7B-Base trên GPU cùng tập văn bản dùng để chấm nó.

    ``text`` mặc định là WikiText-2 test; tên khác phải có trong ``extra_assets`` của ``config.yaml``.
    ``expected``: bản lưu có ``fp32_reference``; ``measure`` dừng ngay nếu FP32 của máy này không trùng nó.
    ``batch_size`` mặc định là ``mechanism.batch_size``. ``documents`` giới hạn số tài liệu đầu tiên; ``pilot`` chỉ chấm vài cửa sổ để thử mã.
    """

    def __init__(self, config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0",
                 text: str = "wikitext_test", documents: int | None = None, batch_size: int | None = None,
                 expected: Path | None = None) -> None:
        """Nạp mô hình lên ``device`` và cắt văn bản thành các lô cửa sổ."""
        import torch

        from src.gpu.checkpoint import Checkpoint
        from src.gpu.evaluator import QwenModel, WindowBuilder
        from src.gpu.texts import load_windows

        folder = assets_root / "model"
        self.torch, self.device = torch, device
        self.names = config.target_tensor_names()
        self.checkpoint = Checkpoint(folder)
        windows = load_windows(config, assets_root, folder, text, documents, pilot)
        self.batches = WindowBuilder.group_by_length(windows, batch_size or int(config["mechanism"]["batch_size"]))
        self.qwen = QwenModel(folder, device=device)
        self.state = self.qwen.model.state_dict()
        self.originals: list[tuple[str, Any]] = []
        self.expected = json.loads(expected.read_text(encoding="utf-8"))["evaluation"]["fp32_reference"] if expected else None

    def losses(self, batch: list) -> list[float]:
        """Tổng NLL của từng cửa sổ trong một lô; GPU hết bộ nhớ thì chia đôi lô rồi chấm lại.

        Logits chỉ được tính ở token được chấm (khoảng một nửa số token), và kết quả của cả lô về CPU một lần.
        """
        import torch.nn.functional as F

        torch, model = self.torch, self.qwen.model
        try:
            ids = torch.tensor([list(w.token_ids) for w in batch], dtype=torch.long, device=self.device)
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
            states = torch.cat([hidden[row, w.scored_start - 1: -1] for row, w in enumerate(batch)])
            targets = torch.cat([ids[row, w.scored_start:] for row, w in enumerate(batch)])
            losses = [F.cross_entropy(model.lm_head(some).float(), wanted, reduction="none").double()
                      for some, wanted in zip(states.split(LOGIT_ROWS), targets.split(LOGIT_ROWS), strict=True)]
            sizes = [len(w.token_ids) - w.scored_start for w in batch]
            return torch.stack([part.sum() for part in torch.cat(losses).split(sizes)]).tolist()
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        torch.cuda.empty_cache()
        half = len(batch) // 2
        return self.losses(batch[:half]) + self.losses(batch[half:])

    def score(self) -> dict[str, Any]:
        """PPL và NLL từng tài liệu của trọng số đang nằm trong mô hình."""
        torch, nll, tokens = self.torch, {}, {}
        with torch.no_grad():
            for batch in self.batches:
                for w, loss in zip(batch, self.losses(batch), strict=True):
                    nll[w.doc_index] = nll.get(w.doc_index, 0.0) + loss
                    tokens[w.doc_index] = tokens.get(w.doc_index, 0) + len(w.token_ids) - w.scored_start
        total, count = sum(nll.values()), sum(tokens.values())
        return dict(ppl=float(np.exp(total / count)), total_nll=total, total_tokens=count,
                    doc_stats=[dict(doc_index=d, nll=nll[d], tokens=tokens[d]) for d in sorted(nll)])

    def weights(self):
        """Lần lượt trả ``(thứ tự, tên, trọng số gốc FP64)`` của mọi ma trận đích; bản gốc đọc từ ổ một lần rồi giữ trên GPU."""
        self.originals = self.originals or list(self.checkpoint.iter_tensors(self.names, device=self.device))
        for index, (name, tensor) in enumerate(self.originals):
            yield index, name, tensor.to(self.torch.float64)

    def install(self, restore: Callable[[int, str, Any], Any]) -> dict[str, float]:
        """Thay mọi ma trận đích bằng ``restore(index, name, w)``; trả MSE trọng số và số trọng số."""
        sse, size = 0.0, 0
        with self.torch.no_grad():
            for index, name, values in self.weights():
                restored = restore(index, name, values)
                sse += float(((restored - values) ** 2).sum())
                size += values.numel()
                self.state[name].copy_(restored.to(self.state[name].dtype))
        return dict(mse=sse / size, n=size)

    def measure(self, jobs: dict[str, Callable[[int, str, Any], Any]]) -> dict[str, dict]:
        """Chấm FP32 trước, rồi từng biến thể trong ``jobs`` (tên → hàm ``restore``)."""
        results = {"fp32_reference": self.score()}
        if self.expected:
            check_reference(results["fp32_reference"], self.expected)
        for number, (key, restore) in enumerate(jobs.items(), start=1):
            weight = self.install(restore)
            results[key] = dict(self.score(), **weight)
            print_progress(number, len(jobs), key, f"PPL={results[key]['ppl']:.4f} | MSE={results[key]['mse']:.3e}")
        return results
