"""Khung chung của mọi thí nghiệm GPU: nạp mô hình, thay trọng số ngay trong bộ nhớ rồi chấm lại NLL.

Mỗi thí nghiệm chỉ cần viết hàm ``restore(index, name, w)`` trả trọng số khôi phục của một ma trận; ``Scorer.measure`` lo phần còn lại,
nên mọi thí nghiệm dùng cùng tài liệu, cùng cửa sổ và cùng cách tính NLL.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.core.config import Config
from src.core.io import print_progress


class Scorer:
    """Một mô hình trên GPU cùng tập văn bản dùng để chấm nó.

    ``model`` và ``text`` là tên trong ``extra_assets`` của ``config.yaml``; mặc định là Qwen3-1.7B-Base và WikiText-2 test.
    ``documents`` giới hạn số tài liệu đầu tiên; ``pilot`` chỉ chấm vài cửa sổ để thử mã.
    """

    def __init__(self, config: Config, assets_root: Path, pilot: bool, device: str = "cuda:0", model: str = "qwen",
                 text: str = "wikitext_test", documents: int | None = None) -> None:
        """Nạp mô hình lên ``device`` và cắt văn bản thành các lô cửa sổ."""
        import torch

        from src.gpu.checkpoint import Checkpoint
        from src.gpu.evaluator import QwenModel, WindowBuilder
        from src.gpu.texts import load_windows, model_folder

        folder = model_folder(assets_root, model)
        layers = config["model"]["layers"] if model == "qwen" else config["extra_assets"]["models"][model]["layers"]
        self.torch, self.device = torch, device
        self.names = config.target_tensor_names(int(layers))
        self.checkpoint = Checkpoint(folder)
        windows = load_windows(config, assets_root, folder, text, documents, pilot)
        self.batches = WindowBuilder.group_by_length(windows, int(config["mechanism"]["batch_size"]))
        self.qwen = QwenModel(folder, device=device)
        self.state = self.qwen.model.state_dict()

    def score(self) -> dict[str, Any]:
        """PPL và NLL từng tài liệu của trọng số đang nằm trong mô hình."""
        import torch.nn.functional as F

        torch, nll, tokens = self.torch, {}, {}
        with torch.no_grad():
            for batch in self.batches:
                ids = torch.tensor([list(w.token_ids) for w in batch], dtype=torch.long, device=self.device)
                logits = self.qwen.model(input_ids=ids, use_cache=False).logits
                for row, w in enumerate(batch):
                    loss = F.cross_entropy(logits[row, w.scored_start - 1: -1].float(), ids[row, w.scored_start:],
                                           reduction="none").double().sum().item()
                    nll[w.doc_index] = nll.get(w.doc_index, 0.0) + loss
                    tokens[w.doc_index] = tokens.get(w.doc_index, 0) + len(w.token_ids) - w.scored_start
        total, count = sum(nll.values()), sum(tokens.values())
        return dict(ppl=float(np.exp(total / count)), total_nll=total, total_tokens=count,
                    doc_stats=[dict(doc_index=d, nll=nll[d], tokens=tokens[d]) for d in sorted(nll)])

    def weights(self):
        """Lần lượt trả ``(thứ tự, tên, trọng số gốc FP64)`` của mọi ma trận đích."""
        for index, (name, tensor) in enumerate(self.checkpoint.iter_tensors(self.names, device=self.device)):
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
        for number, (key, restore) in enumerate(jobs.items(), start=1):
            weight = self.install(restore)
            results[key] = dict(self.score(), **weight)
            print_progress(number, len(jobs), key, f"PPL={results[key]['ppl']:.4f} | MSE={results[key]['mse']:.3e}")
        return results
