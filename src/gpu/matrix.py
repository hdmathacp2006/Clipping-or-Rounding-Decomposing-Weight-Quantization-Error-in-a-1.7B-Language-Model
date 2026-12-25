"""Lượt GPU chính trên Modal: quét trọng số, chấm mô hình và đóng gói bản lưu có SHA-256."""
from __future__ import annotations

import hashlib
import struct
import time
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable

from src.core.config import Config
from src.core.io import ensure_clean_dir, host_peak_rss_bytes, print_progress, read_json, sha256_file, write_json
from src.gpu.checkpoint import Checkpoint, VariantCodec, load_wikitext_articles
from src.gpu.evaluator import ModelEvaluator, QwenModel, ReferenceCache, WindowBuilder
from src.quant.ops import ops_for
from src.quant.quantize import ErrorBreakdown
from src.quant.strategies import build_all_strategies
from src.quant.strategy import ClipStrategy, ThresholdRequest


def run_directory(base_dir: str | Path, run_id: str) -> Path:
    """Thư mục của lượt ``run_id``; từ chối tên có ký tự lạ."""
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return Path(base_dir) / run_id


class SnapshotStore:
    """Ghi các tệp JSON của một lượt và bản kê SHA-256 của chúng."""

    def __init__(self, root: str | Path) -> None:
        """Tạo thư mục bản lưu nếu chưa có."""
        self.root = ensure_clean_dir(root)
        self.snapshot_dir = ensure_clean_dir(self.root / "snapshot")

    def save_artifact(self, name: str, payload: Any) -> Path:
        """Ghi một tệp JSON vào bản lưu."""
        return write_json(self.snapshot_dir / name, payload)

    def finalize_manifest(self, config_fingerprint: str) -> Path:
        """Băm mọi tệp JSON và ghi ``manifest.json``."""
        files: dict[str, str] = {}
        for path in sorted(self.snapshot_dir.glob("*.json")):
            if path.name == "manifest.json":
                continue
            files[path.name] = sha256_file(path)
        manifest = {
            "config_fingerprint": config_fingerprint,
            "files": files,
        }
        return write_json(self.snapshot_dir / "manifest.json", manifest)


class WeightSweeper:
    """Đo MSE của mọi phương án trên một dãy ma trận, cộng dồn bằng FP64."""

    def __init__(
        self,
        strategies: dict[str, ClipStrategy],
        bits_list: tuple[int, ...],
        chunk_elements: int = 1_048_576,
    ) -> None:
        """Giữ các phương án, các số bit và cỡ khúc khi dựng histogram."""
        self.strategies = strategies
        self.bits_list = bits_list
        self.chunk_elements = int(chunk_elements)

    def run(self, tensors: Iterable[tuple[str, Any]]) -> dict[str, Any]:
        """Tổng sai số cắt và làm tròn của từng ``(phương án, số bit)`` trên mọi tensor."""
        totals: dict[tuple[str, int], ErrorBreakdown] = {
            (m, b): ErrorBreakdown.empty()
            for m in self.strategies
            for b in self.bits_list
        }
        thresholds: dict[tuple[str, int], dict[str, float]] = {
            (m, b): {} for m in self.strategies for b in self.bits_list
        }
        elapsed: dict[tuple[str, int], float] = {
            (m, b): 0.0 for m in self.strategies for b in self.bits_list
        }

        for name, tensor in tensors:
            backend = ops_for(tensor)
            st = backend.stats(tensor)
            for bits in self.bits_list:
                req = ThresholdRequest(
                    values=tensor,
                    bits=bits,
                    stats=st,
                    chunk_elements=self.chunk_elements,
                )
                for m_name, strategy in self.strategies.items():
                    t0 = time.perf_counter()
                    res = strategy.quantize(req)
                    elapsed[(m_name, bits)] += time.perf_counter() - t0
                    totals[(m_name, bits)] = totals[(m_name, bits)] + res.breakdown
                    thresholds[(m_name, bits)][name] = res.threshold

        summary: dict[str, Any] = {}
        for (m_name, bits), brk in totals.items():
            key = f"{m_name}_int{bits}"
            strat = self.strategies[m_name]
            summary[key] = {
                "method": m_name,
                "bits": bits,
                "granularity": strat.granularity,
                "group_size": getattr(strat, "group_size", None),
                "elapsed_s": elapsed[(m_name, bits)],
                "peak_rss_bytes": host_peak_rss_bytes(),
                **brk.to_row(),
                "thresholds": thresholds[(m_name, bits)],
            }
        return summary


def clear_cuda_cache(device: str) -> None:
    """Trả bộ nhớ CUDA không dùng; không làm gì nếu chạy CPU."""
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def no_grad_context() -> Any:
    """``torch.no_grad()``, chỉ nạp torch khi được gọi."""
    import torch

    return torch.no_grad()


class EvaluationStage:
    """Chấm FP32 và các cấu hình lượng tử trên WikiText-2."""

    def __init__(self, config: Config, assets_root: Path, run_root: Path) -> None:
        """``assets_root``: mô hình và dữ liệu; ``run_root``: nơi ghi các tệp trọng số của lượt."""
        self.config = config
        self.assets_root = assets_root
        self.run_root = run_root

    def load_eval_windows(self, pilot: bool) -> tuple[Any, ...]:
        """Tách token các bài WikiText-2 và cắt thành cửa sổ; ``pilot`` chỉ lấy vài bài đầu."""
        from transformers import AutoTokenizer

        manifest = read_json(self.assets_root / "manifest.json")
        articles = load_wikitext_articles(
            self.assets_root / manifest["dataset_parquet"],
            self.config["dataset"]["article_heading"],
        )
        eval_cfg = self.config["evaluation"]
        if pilot:
            articles = articles[: int(eval_cfg["pilot_articles"])]
        tokenizer = AutoTokenizer.from_pretrained(
            str(self.assets_root / "model"), local_files_only=True
        )
        doc_tokens = [tokenizer.encode(text, add_special_tokens=False) for text in articles]
        builder = WindowBuilder(context=int(eval_cfg["context"]), stride=int(eval_cfg["stride"]))
        windows = builder.build(doc_tokens)
        builder.verify_no_duplicates(windows, [len(tokens) for tokens in doc_tokens])
        if not pilot:
            return windows
        by_doc: dict[int, list[Any]] = {}
        for window in windows:
            by_doc.setdefault(window.doc_index, []).append(window)
        selected: list[Any] = []
        for column in range(max((len(group) for group in by_doc.values()), default=0)):
            selected.extend(group[column] for group in by_doc.values() if column < len(group))
            if len(selected) >= int(eval_cfg["pilot_windows"]):
                break
        return tuple(selected[: int(eval_cfg["pilot_windows"])])

    def ensure_variant_file(
        self,
        checkpoint: Checkpoint,
        codec: VariantCodec,
        tensor_names: tuple[str, ...],
        key: str,
        entry: dict[str, Any],
        device: str,
    ) -> tuple[Path, int]:
        """Tệp trọng số đã lượng tử của một cấu hình: dùng lại nếu có, không thì tạo; trả cả số byte."""
        variant_file = self.run_root / "variants" / f"{key}.safetensors"
        if variant_file.exists():
            return variant_file, variant_file.stat().st_size
        strategy = build_all_strategies(self.config["quantization"])[entry["method"]]
        store = getattr(strategy, "quantize_for_storage", None)
        group_quant_fn = (lambda t, b, _g: store(ThresholdRequest(t, b))) if store else None
        saved = codec.save_variant(
            checkpoint=checkpoint,
            tensor_names=tensor_names,
            thresholds=entry["thresholds"],
            bits=int(entry["bits"]),
            output_path=variant_file,
            device=device,
            group_size=entry.get("group_size"),
            group_quant_fn=group_quant_fn,
        )
        return variant_file, int(saved["bytes"])

    def restore_original_weights(
        self,
        state_dict: dict[str, Any],
        backup_weights: dict[str, Any] | None,
        checkpoint: Checkpoint,
        tensor_names: tuple[str, ...],
        device: str,
    ) -> None:
        """Trả trọng số FP32 gốc về mô hình, từ bản sao trong VRAM hoặc đọc lại từ đĩa."""
        with no_grad_context():
            if backup_weights is not None:
                for name, orig in backup_weights.items():
                    state_dict[name].copy_(orig)
            else:
                for name, orig in checkpoint.iter_tensors(tensor_names, device="cpu"):
                    state_dict[name].copy_(orig.to(device=device, dtype=state_dict[name].dtype))

    def _score_variant(self, evaluator: ModelEvaluator, label: str) -> dict:
        """Chấm trọng số đang nằm trong mô hình, kèm đỉnh VRAM lúc forward."""
        import torch

        device = evaluator.model.device
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        score = evaluator.evaluate(reference=False, label=label, batch_size=int(self.config["evaluation"]["batch_size"]))
        if str(device).startswith("cuda"):
            score["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        return score

    @staticmethod
    def _load_storage_weights(state_dict: dict, path: Path) -> None:
        """Chép trọng số từ tệp ``.pt`` vào mô hình, đổi về kiểu của mô hình."""
        import torch

        stored = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        with no_grad_context():
            for name, value in stored.items():
                state_dict[name].copy_(value)

    @staticmethod
    def windows_hash(windows: tuple[Any, ...]) -> str:
        """SHA-256 của mọi cửa sổ (tài liệu, vị trí, token): hai lượt chỉ so được khi mã này trùng nhau."""
        digest = hashlib.sha256()
        for w in windows:
            digest.update(struct.pack("<4Q", w.doc_index, w.window_index, w.scored_start, len(w.token_ids)))
            digest.update(struct.pack(f"<{len(w.token_ids)}I", *w.token_ids))
        return digest.hexdigest()

    def _score_reference(self, qwen: QwenModel, evaluator: ModelEvaluator, windows: tuple[Any, ...]) -> dict[str, Any]:
        """Điểm của FP32, thời gian forward, và độ lệch NLL lớn nhất khi chạy FP32 lần thứ hai."""
        eval_cfg = self.config["evaluation"]
        ref = evaluator.evaluate(reference=True, label="fp32_ref", batch_size=int(eval_cfg.get("batch_size", 128)))
        ref["inference_timing"] = qwen.inference_seconds(windows, eval_cfg)
        ref["windows_sha256"] = self.windows_hash(windows)
        if eval_cfg.get("repeat_fp32_reference", False):
            repeat = self._score_variant(evaluator, "fp32_reference_repeat")
            if "forward_peak_allocated_bytes" in repeat:
                ref["forward_peak_allocated_bytes"] = repeat["forward_peak_allocated_bytes"]
            ref["fp32_repeat_max_doc_nll_per_token_delta"] = max(
                abs(a["nll"] - b["nll"]) / a["tokens"] for a, b in zip(ref["doc_stats"], repeat["doc_stats"], strict=True))
        print_progress(0, 1, "fp32_reference", f"PPL={ref['ppl']:.4f} | {ref['elapsed_s']:.1f}s")
        return ref

    def _score_integer(self, qwen: QwenModel, evaluator: ModelEvaluator, windows: tuple[Any, ...], sweep_summary: dict[str, Any],
                       shared_bytes: int, device: str) -> dict[str, Any]:
        """Lần lượt lưu, nạp lại và chấm từng cấu hình INT4/INT8; trọng số gốc được trả lại sau mỗi cấu hình."""
        checkpoint, codec = Checkpoint(self.assets_root / "model"), VariantCodec()
        names, state = self.config.target_tensor_names(), qwen.model.state_dict()
        keep = int(self.config["model"]["layers"]) <= 32
        backup = {k: state[k].detach().clone() for k in names} if keep else None
        results: dict[str, Any] = {}
        for index, (key, entry) in enumerate(sweep_summary.items(), start=1):
            path, variant_bytes = self.ensure_variant_file(checkpoint, codec, names, key, entry, device)
            qwen.synchronize()
            start = perf_counter()
            with no_grad_context():
                for k, v in codec.restore_variant(path, device="cpu").items():
                    state[k].copy_(v.to(device=device, dtype=state[k].dtype))
            qwen.synchronize()
            restore_seconds = perf_counter() - start
            score = self._score_variant(evaluator, key)
            score.update(restore_seconds=restore_seconds, variant_bytes=variant_bytes, unquantized_weight_bytes=shared_bytes,
                         inference_timing=qwen.inference_seconds(windows, self.config["evaluation"]),
                         model_weight_bytes=shared_bytes + variant_bytes)
            results[key] = score
            print_progress(index, len(sweep_summary), key, f"PPL={score['ppl']:.4f} | {score['elapsed_s']:.1f}s")
            self.restore_original_weights(state, backup, checkpoint, names, device)
            clear_cuda_cache(device)
        return results

    def _score_float_storage(self, qwen: QwenModel, evaluator: ModelEvaluator, windows: tuple[Any, ...], folder: Path) -> dict[str, Any]:
        """Lưu cả mô hình ở FP16 và BF16, nạp lại thành FP32 rồi chấm; ``folder/fp32.pt`` là bản gốc."""
        import torch

        eval_cfg, state, results = self.config["evaluation"], qwen.model.state_dict(), {}
        modes = [("float16_storage", torch.float16, "include_fp16_storage"), ("bfloat16_storage", torch.bfloat16, "include_bfloat16_storage")]
        for index, (label, dtype, _) in enumerate(mode for mode in modes if eval_cfg.get(mode[2])):
            if index:
                self._load_storage_weights(state, folder / "fp32.pt")
            path = folder / f"{label}.pt"
            torch.save({k: v.to(device="cpu", dtype=dtype) if v.is_floating_point() else v.cpu() for k, v in state.items()}, path)
            qwen.synchronize()
            start = perf_counter()
            self._load_storage_weights(state, path)
            qwen.synchronize()
            restore_seconds = perf_counter() - start
            score = self._score_variant(evaluator, label)
            score.update(inference_timing=qwen.inference_seconds(windows, eval_cfg), model_weight_bytes=path.stat().st_size,
                         restore_seconds=restore_seconds)
            results[label] = score
            path.unlink()
        return results

    def run(self, sweep_summary: dict[str, Any], pilot: bool, device: str) -> dict[str, Any]:
        """Chấm FP32, mọi cấu hình số nguyên trong ``sweep_summary`` và hai cách lưu FP16/BF16."""
        import torch

        windows = self.load_eval_windows(pilot=pilot)
        qwen = QwenModel(self.assets_root / "model", device=device)
        evaluator = ModelEvaluator(model=qwen, windows=windows, cache=ReferenceCache(cache_dir=None),
                                   logits_positions_per_window=int(self.config["evaluation"]["logits_positions_per_window"]))
        reference = self._score_reference(qwen, evaluator, windows)
        folder, state = self.run_root / "weight_sizes", qwen.model.state_dict()
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(state, folder / "fp32.pt")
        reference["model_weight_bytes"] = (folder / "fp32.pt").stat().st_size
        target = set(self.config.target_tensor_names())
        torch.save({k: v for k, v in state.items() if k not in target}, folder / "unquantized.pt")
        shared_bytes = (folder / "unquantized.pt").stat().st_size
        scored = self._score_integer(qwen, evaluator, windows, sweep_summary, shared_bytes, device)
        scored.update(self._score_float_storage(qwen, evaluator, windows, folder))
        (folder / "fp32.pt").unlink()
        for score in scored.values():
            score["delta_ppl"] = score["ppl"] - reference["ppl"]
        return {"fp32_reference": reference, **scored}


class ExperimentRunner:
    """Điều phối các bước GPU ``sweep`` → ``evaluate`` → ``export`` của một lượt."""

    def __init__(
        self,
        config: Config,
        assets_root: str | Path,
        runs_root: str | Path,
        run_id: str,
        commit_hook: Callable[[], None] | None = None,
    ) -> None:
        """``commit_hook`` được gọi sau mỗi bước để lưu volume của Modal."""
        self.config = config
        self.assets_root = Path(assets_root)
        self.root = run_directory(runs_root, run_id)
        self.store = SnapshotStore(self.root)
        self.commit_hook = commit_hook

    def sweep(self, device: str = "cuda:0", strategy: str = "") -> dict[str, Any]:
        """Đo MSE trọng số của các phương án được yêu cầu trên 196 ma trận."""
        q_cfg = self.config["quantization"]
        strategies = build_all_strategies(q_cfg)
        if strategy:
            if strategy not in strategies:
                raise ValueError(f"Unknown strategy {strategy!r}. Choose from {list(strategies)}.")
            strategies = {strategy: strategies[strategy]}
        checkpoint = Checkpoint(self.assets_root / "model")
        bits_list = tuple(int(b) for b in self.config["quantization"]["bits"])
        sweeper = WeightSweeper(
            strategies=strategies,
            bits_list=bits_list,
            chunk_elements=int(self.config["quantization"]["chunk_elements"]),
        )
        summary = sweeper.run(
            checkpoint.iter_tensors(self.config.target_tensor_names(), device=device)
        )
        self.store.save_artifact("sweep_summary.json", summary)
        if self.commit_hook is not None:
            self.commit_hook()
        return summary

    def evaluate(self, pilot: bool = False, device: str = "cuda:0") -> dict[str, Any]:
        """Chấm FP32 và mọi cấu hình đã quét."""
        sweep_summary = read_json(self.store.snapshot_dir / "sweep_summary.json")
        stage = EvaluationStage(self.config, self.assets_root, self.root)
        results = stage.run(sweep_summary, pilot=pilot, device=device)
        filename = "pilot_eval.json" if pilot else "eval_summary.json"
        self.store.save_artifact(filename, results)
        if self.commit_hook is not None:
            self.commit_hook()
        return results

    def export(self) -> Path:
        """Ghi bản kê SHA-256 để máy cục bộ phát lại."""
        manifest_path = self.store.finalize_manifest(self.config.fingerprint)
        if self.commit_hook is not None:
            self.commit_hook()
        return manifest_path
