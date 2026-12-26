"""Lượt ma trận PPL của ``matrix.py`` chia cho nhiều GPU, dùng trên Kaggle T4 x2. Cách tính mọi con số giữ nguyên.

Mỗi GPU giữ một bản mô hình FP32 và chấm một phần cửa sổ của **mọi** cấu hình; NLL từng cửa sổ được ghép lại ở tiến trình chính.
So với chạy trên một GPU, chỉ bỏ những việc không làm đổi kết quả:

* logits chỉ tính ở token được chấm (khoảng một nửa); phần ngữ cảnh vẫn đi qua mọi tầng;
* BF16 không chấm lại nếu mọi trọng số trùng FP32 từng bit;
* thay cho lượt FP32 thứ hai, mỗi GPU chấm lại một lô của GPU kế bên, để đo độ lệch giữa hai GPU;
* logits FP32 nằm trong bộ nhớ GPU, KL tính tại chỗ bằng FP64.

Chạy: ``python scripts/run_multi_gpu.py --run-id <id> --stage pilot|full``
Phụ trách: TV2.
"""
from __future__ import annotations

import io
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

import numpy as np

from src.core.config import Config
from src.core.io import read_json, write_json
from src.gpu.checkpoint import Checkpoint, VariantCodec
from src.gpu.evaluator import QwenModel, TokenWindow, WindowBuilder
from src.gpu.matrix import EvaluationStage, WeightSweeper
from src.quant.strategies import build_all_strategies

LOGIT_ROWS = 2048  # số vị trí tính logits một lần; 2.048 dòng FP32 chiếm 1,2 GB


def share_batches(windows: Sequence[TokenWindow], batch_size: int, parts: int) -> list[list[list[TokenWindow]]]:
    """Chia các lô cho ``parts`` GPU sao cho số token gần bằng nhau; mỗi cửa sổ thuộc đúng một GPU."""
    shares: list[list[list[TokenWindow]]] = [[] for _ in range(parts)]
    load = [0] * parts
    for batch in WindowBuilder.group_by_length(windows, batch_size):
        lightest = load.index(min(load))
        shares[lightest].append(batch)
        load[lightest] += sum(len(w.token_ids) for w in batch)
    return shares


class ByteCounter(io.RawIOBase):
    """Tệp giả chỉ đếm byte, để biết ``torch.save`` ghi bao nhiêu mà không tốn đĩa."""

    def __init__(self) -> None:
        """Bắt đầu từ 0 byte."""
        self.size = 0

    def writable(self) -> bool:
        """Luôn ghi được."""
        return True

    def write(self, data: Any) -> int:
        """Cộng độ dài của ``data``."""
        count = memoryview(data).nbytes
        self.size += count
        return count


def saved_bytes(state: dict[str, Any]) -> int:
    """Dung lượng tệp ``torch.save`` của ``state``."""
    import torch

    counter = ByteCounter()
    torch.save(state, counter)
    return counter.size


class ShareScorer:
    """Chấm phần cửa sổ của một GPU; nhớ logits FP32 trên chính GPU đó."""

    def __init__(self, qwen: QwenModel, positions: int) -> None:
        """``positions``: số vị trí cuối mỗi cửa sổ dùng để so logits."""
        self.qwen, self.positions = qwen, positions
        self.reference: dict[int, Any] = {}

    def _forward(self, batch: Sequence[TokenWindow]) -> tuple[list[float], Any, list[int]]:
        """NLL từng cửa sổ, logits ở các vị trí lấy mẫu, và số vị trí lấy mẫu của từng cửa sổ."""
        import torch
        import torch.nn.functional as F

        model = self.qwen.model
        ids = torch.tensor([w.token_ids for w in batch], dtype=torch.long, device=self.qwen.device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        states = torch.cat([hidden[row, w.scored_start - 1: -1] for row, w in enumerate(batch)])
        targets = torch.cat([ids[row, w.scored_start:] for row, w in enumerate(batch)])
        sizes = [len(w.token_ids) - w.scored_start for w in batch]
        ends = np.cumsum(sizes)
        kept = [min(self.positions, size) for size in sizes]
        wanted = np.concatenate([np.arange(end - k, end) for end, k in zip(ends, kept)])
        losses, samples = [], []
        for begin in range(0, len(targets), LOGIT_ROWS):
            stop = min(begin + LOGIT_ROWS, len(targets))
            logits = model.lm_head(states[begin:stop]).float()
            losses.append(F.cross_entropy(logits, targets[begin:stop], reduction="none").double())
            inside = wanted[(wanted >= begin) & (wanted < stop)] - begin
            samples.append(logits[torch.as_tensor(inside, device=logits.device)])
        nll = [float(part.sum()) for part in torch.cat(losses).split(sizes)]
        return nll, torch.cat(samples), kept

    def score(self, batches: Sequence[Sequence[TokenWindow]], reference: bool = False, compare: bool = True) -> dict[str, list[float]]:
        """``{số thứ tự cửa sổ: [NLL, Σ lệch², Σ logits FP32², ΣKL, số vị trí]}``; ``compare=False`` chỉ tính NLL."""
        import torch

        result: dict[str, list[float]] = {}
        with torch.inference_mode():
            for batch in batches:
                nll, samples, kept = self._forward(batch)
                for w, loss, sample in zip(batch, nll, samples.split(kept), strict=True):
                    if reference:
                        self.reference[w.window_index] = sample.clone()
                    gaps = self._gaps(w, sample) if compare and not reference else (0.0, 0.0, 0.0)
                    result[str(w.window_index)] = [loss, *gaps, len(sample)]
        return result

    def _gaps(self, window: TokenWindow, sample: Any) -> tuple[float, float, float]:
        """(Σ lệch², Σ logits FP32², ΣKL) của một cửa sổ, tính bằng FP64."""
        import torch

        ref, q = self.reference[window.window_index].double(), sample.double()
        log_p, log_q = torch.log_softmax(ref, dim=-1), torch.log_softmax(q, dim=-1)
        return tuple(torch.stack([((q - ref) ** 2).sum(), (ref ** 2).sum(), (log_p.exp() * (log_p - log_q)).sum()]).tolist())


class Worker:
    """Việc của một GPU: lượng tử phần cấu hình của mình, rồi chấm phần cửa sổ của mình trên mọi cấu hình."""

    def __init__(self, rank: int, devices: Sequence[str], config: Config, assets: Path, work: Path, pilot: bool) -> None:
        """``work``: thư mục tạm chung của các GPU."""
        self.rank, self.count, self.device = rank, len(devices), devices[rank]
        self.config, self.assets, self.work, self.pilot = config, assets, work, pilot
        self.stage = EvaluationStage(config, assets, work)
        self.names = config.target_tensor_names()
        self.checkpoint, self.codec = Checkpoint(assets / "model"), VariantCodec()
        self.modes: dict[str, dict[str, Any]] = {}

    def quantize(self) -> None:
        """Đo MSE và lưu tệp trọng số của các cấu hình được giao; GPU khác đọc lại các tệp này."""
        settings = self.config["quantization"]
        strategies = build_all_strategies(settings)
        jobs = [(name, int(bits)) for name in strategies for bits in settings["bits"]][self.rank::self.count]
        summary: dict[str, Any] = {}
        for name, bits in jobs:
            sweeper = WeightSweeper({name: strategies[name]}, (bits,), int(settings["chunk_elements"]))
            summary |= sweeper.run(self.checkpoint.iter_tensors(self.names, device=self.device))
        for key, entry in summary.items():
            path, size = self.stage.ensure_variant_file(self.checkpoint, self.codec, self.names, key, entry, self.device)
            entry["variant_bytes"] = size
        write_json(self.work / f"sweep_{self.rank}.json", summary)

    def load(self) -> None:
        """Nạp mô hình và nhận phần cửa sổ của GPU này."""
        settings = self.config["evaluation"]
        self.windows = self.stage.load_eval_windows(pilot=self.pilot)
        self.shares = share_batches(self.windows, int(settings["batch_size"]), self.count)
        self.qwen = QwenModel(self.assets / "model", device=self.device)
        self.state = self.qwen.model.state_dict()
        self.scorer = ShareScorer(self.qwen, int(settings["logits_positions_per_window"]))

    def measure(self, label: str, **extra: Any) -> None:
        """Chấm trọng số đang nằm trong mô hình; mỗi cấu hình chỉ một GPU đo thời gian forward."""
        import torch

        cuda = self.device.startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        self.qwen.synchronize()
        start = perf_counter()
        scored = self.scorer.score(self.shares[self.rank], reference=label == "fp32_reference")
        self.qwen.synchronize()
        entry = dict(extra, windows=scored, elapsed_s=perf_counter() - start)
        if cuda:
            entry["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
        if len(self.modes) % self.count == self.rank:
            entry["inference_timing"] = self.qwen.inference_seconds(self.windows, self.config["evaluation"])
        self.modes[label] = entry
        if self.rank == 0:
            print(f"  {label:<20} {entry['elapsed_s']:7.1f} s", flush=True)

    def score_floats(self) -> None:
        """FP32 làm mốc, đối chiếu chéo với GPU kế bên, rồi FP16 và BF16."""
        import torch

        settings, floats = self.config["evaluation"], dict(self.qwen.model.named_parameters())  # embedding dùng chung chỉ kể một lần
        target = set(self.names)
        size = (lambda state: saved_bytes(state)) if self.rank == 0 else (lambda state: 0)
        full = size(self.state)
        self.shared_bytes = size({k: v for k, v in self.state.items() if k not in target})
        self.measure("fp32_reference", model_weight_bytes=full)
        self.cross_check = self.scorer.score(self.shares[(self.rank + 1) % self.count][:1], compare=False)
        for label, dtype, flag in (("bfloat16_storage", torch.bfloat16, "include_bfloat16_storage"),
                                   ("float16_storage", torch.float16, "include_fp16_storage")):
            if not settings.get(flag):
                continue
            stored = size({k: v.to(dtype) if v.is_floating_point() else v for k, v in self.state.items()})
            changed = {k: _compact(v) for k, v in floats.items() if not torch.equal(v.to(dtype).to(v.dtype), v)}
            if not changed:
                self.modes[label] = {"same_as": "fp32_reference", "model_weight_bytes": stored}
                continue
            with torch.no_grad():
                for name in changed:
                    floats[name].copy_(floats[name].to(dtype))
            self.measure(label, model_weight_bytes=stored)
            with torch.no_grad():
                for name, original in changed.items():
                    floats[name].copy_(original)

    def score_integers(self, sweep: dict[str, Any]) -> None:
        """Nạp từng tệp INT4/INT8 thẳng lên GPU rồi chấm; mỗi tệp ghi đè đủ mọi ma trận đích nên không cần trả lại bản gốc."""
        import torch

        for key, entry in sweep.items():
            self.qwen.synchronize()
            start, seen = perf_counter(), 0
            with torch.no_grad():
                for name, value in self.codec.iter_variant(self.work / "variants" / f"{key}.safetensors", self.device):
                    self.state[name].copy_(value)
                    seen += 1
            if seen != len(self.names):
                raise ValueError(f"{key}: {seen} tensors restored, expected {len(self.names)}")
            self.qwen.synchronize()
            self.measure(key, restore_seconds=perf_counter() - start, variant_bytes=entry["variant_bytes"],
                         unquantized_weight_bytes=self.shared_bytes, model_weight_bytes=self.shared_bytes + entry["variant_bytes"])


def _compact(values: Any) -> Any:
    """Bản sao trong RAM, giữ ở BF16 nếu không mất bit nào (checkpoint gốc là BF16) để tốn nửa bộ nhớ."""
    import torch

    short = values.detach().to(torch.bfloat16)
    return (short if torch.equal(short.to(values.dtype), values) else values.detach()).cpu().clone()


def _work(rank: int, devices: list[str], config: Config, assets: Path, work: Path, pilot: bool, barrier: Any) -> None:
    """Tiến trình của một GPU; ``barrier`` chờ mọi GPU lưu xong tệp trọng số."""
    worker = Worker(rank, devices, config, assets, work, pilot)
    worker.quantize()
    barrier.wait()
    worker.load()
    worker.score_floats()
    worker.score_integers(_merged_sweep(config, work, len(devices)))
    write_json(work / f"score_{rank}.json", {"modes": worker.modes, "cross_check": worker.cross_check})


def _merged_sweep(config: Config, work: Path, count: int) -> dict[str, Any]:
    """Bảng MSE của mọi GPU, theo đúng thứ tự phương án rồi số bit."""
    found: dict[str, Any] = {}
    for rank in range(count):
        found |= read_json(work / f"sweep_{rank}.json")
    settings = config["quantization"]
    return {key: found[key] for key in (f"{name}_int{bits}" for name in build_all_strategies(settings) for bits in settings["bits"])}


def merge_mode(windows: Sequence[TokenWindow], parts: Sequence[dict[str, Any]], reference: bool) -> dict[str, Any]:
    """Ghép điểm từng cửa sổ của các GPU thành cùng dạng với ``ModelEvaluator.evaluate``."""
    found: dict[str, list[float]] = {}
    for part in parts:
        if found.keys() & part["windows"].keys():
            raise ValueError("A window was scored by two GPUs")
        found |= part["windows"]
    if set(found) != {str(w.window_index) for w in windows}:
        raise ValueError("Missing or unexpected windows")
    nll, tokens, sums = {}, {}, np.zeros(4)
    for w in windows:
        loss, *gaps = found[str(w.window_index)]
        nll[w.doc_index] = nll.get(w.doc_index, 0.0) + loss
        tokens[w.doc_index] = tokens.get(w.doc_index, 0) + len(w.token_ids) - w.scored_start
        sums += gaps
    squared, base, kl, positions = (float(v) for v in sums)
    total, count = float(sum(nll.values())), int(sum(tokens.values()))
    merged = {k: v for part in reversed(parts) for k, v in part.items() if k != "windows"}
    for key in ("elapsed_s", "forward_peak_allocated_bytes", "restore_seconds", "model_weight_bytes", "unquantized_weight_bytes"):
        values = [part[key] for part in parts if key in part]
        if values:
            merged[key] = max(values)
    return dict(merged, ppl=float(np.exp(total / count)), total_nll=total, total_tokens=count, logits_l2=float(np.sqrt(squared)),
                logits_relative_l2=0.0 if reference or base <= 0 else float(np.sqrt(squared / base)),
                logits_kl=kl / max(positions, 1), logits_positions=int(positions),
                doc_stats=[dict(doc_index=d, nll=nll[d], tokens=tokens[d]) for d in sorted(nll)])


def merge(config: Config, windows: Sequence[TokenWindow], scores: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Bảng điểm của mọi cấu hình, thêm độ lệch lớn nhất giữa hai GPU trên cùng cửa sổ."""
    results: dict[str, Any] = {}
    for label in sorted(scores[0]["modes"], key=lambda name: "same_as" in scores[0]["modes"][name]):  # bản gốc trước, bản trùng sau
        parts = [score["modes"][label] for score in scores]
        if "same_as" in parts[0]:
            source = results[parts[0]["same_as"]]
            results[label] = dict(source, elapsed_s=0.0, model_weight_bytes=max(p["model_weight_bytes"] for p in parts),
                                  same_weights_as=parts[0]["same_as"])
        else:
            results[label] = merge_mode(windows, parts, reference=label == "fp32_reference")
    reference = results["fp32_reference"]
    first = {k: v[0] for score in scores for k, v in score["modes"]["fp32_reference"]["windows"].items()}
    scored = {str(w.window_index): len(w.token_ids) - w.scored_start for w in windows}
    again = {k: v[0] for score in scores for k, v in score["cross_check"].items()}
    for label, score in results.items():
        if label != "fp32_reference":
            score["delta_ppl"] = score["ppl"] - reference["ppl"]
    reference.update(windows_sha256=EvaluationStage.windows_hash(tuple(windows)), cross_gpu_windows=len(again),
                     cross_gpu_max_window_nll_per_token_delta=max(abs(first[k] - v) / scored[k] for k, v in again.items()))
    return results


def run(config: Config, assets: Path, work: Path, pilot: bool, devices: list[str]) -> dict[str, Any]:
    """Chạy một tiến trình cho mỗi GPU trong ``devices``; trả ``sweep`` và ``evaluation`` như lượt một GPU."""
    import torch.multiprocessing as mp

    context = mp.get_context("spawn")
    mp.spawn(_work, args=(devices, config, assets, work, pilot, context.Barrier(len(devices))), nprocs=len(devices), join=True)
    windows = EvaluationStage(config, assets, work).load_eval_windows(pilot=pilot)
    scores = [read_json(work / f"score_{rank}.json") for rank in range(len(devices))]
    return dict(sweep=_merged_sweep(config, work, len(devices)), evaluation=merge(config, windows, scores))
