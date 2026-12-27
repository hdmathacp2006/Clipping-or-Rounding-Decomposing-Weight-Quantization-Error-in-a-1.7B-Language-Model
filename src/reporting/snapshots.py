"""PPL của mọi cấu hình là bao nhiêu? Phát lại các lượt GPU đã lưu, sau khi kiểm SHA-256.

Đầu vào: ``data/saved_runs/matrix``.
Đầu ra: ``results/matrix/<lượt>/<bước>/*.csv``, ``results/gpu_runs.csv``.
Phụ trách: TV1.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only gpu_matrix``
"""
from __future__ import annotations

from typing import Any, Iterator

import numpy as np

from src.core.config import Config
from src.core.io import read_json, save_table, verify_inventory
from src.quant.strategies import STRATEGY_NAMES
from src.reporting.labels import method_label, result_row
from src.reporting.paired import matrix_intervals


class ResultReporter:
    """Đọc bản lưu GPU và đổi thành bảng."""

    def __init__(self, config: Config) -> None:
        """Giữ cấu hình đã kiểm tra."""
        self.config = config

    def _emit_eval_table(self, run: dict[str, Any], stage: str, subdir: str) -> Iterator[dict[str, Any]]:
        """Ghi ``format_comparison.csv`` của một lượt và trả các dòng ``ket_qua.csv``."""
        rows: list[dict[str, Any]] = []
        for name, evaluation in run["evaluation"].items():
            errors = run["sweep"].get(name, {})
            row = {
                "method": name,
                "run_id": run["run_id"],
                "stage": stage,
                "tokens": evaluation["total_tokens"],
                "ppl": evaluation["ppl"],
                "nll_per_token": evaluation["total_nll"] / evaluation["total_tokens"],
                "logits_l2": evaluation["logits_l2"],
                "logits_relative_l2": evaluation.get("logits_relative_l2", ""),
                "logits_kl": evaluation.get("logits_kl", ""),
                "inference_seconds": float(np.median(evaluation["inference_timing"]["seconds"])),
                "model_weight_bytes": evaluation["model_weight_bytes"],
                "mse_clip": errors.get("mse_clip", ""),
                "mse_round": errors.get("mse_round", ""),
                "mse_total": errors.get("mse_total", ""),
                "mse_cross": errors.get("mse_cross", ""),
                "clip_fraction": errors.get("clip_fraction", ""),
                "gpu": run["gpu"],
                "restore_seconds": evaluation.get("restore_seconds", ""),
                "forward_peak_allocated_bytes": evaluation.get("forward_peak_allocated_bytes", ""),
                "fp32_repeat_max_doc_nll_per_token_delta": evaluation.get("fp32_repeat_max_doc_nll_per_token_delta", ""),
            }
            rows.append(row)
            yield result_row(self.config, method_label(name), f"WikiText-2/{subdir}/{row['run_id']}/{stage}",
                             row["tokens"], "logits_l2", row["logits_l2"], row["inference_seconds"],
                             row["model_weight_bytes"], f"PPL={row['ppl']}; sampled logits L2; median forward seconds")
        save_table(
            self.config.path("results") / subdir / run["run_id"] / stage / "format_comparison.csv",
            rows,
        )

    def matrix_runs(self) -> Iterator[tuple[dict, str]]:
        """Các lượt ``matrix`` đã kiểm tra, theo thứ tự cố định."""
        for manifest_path in sorted(self.config.path("snapshots").glob("matrix/*/*/manifest.json")):
            folder = manifest_path.parent
            files = read_json(manifest_path)["files"]
            if set(files) != {"matrix.json"}:
                raise ValueError(f"Invalid matrix manifest: {manifest_path}")
            verify_inventory(folder, files)
            run = read_json(folder / "matrix.json")
            stage = "pilot" if run["pilot"] else "full"
            if folder.name != stage or folder.parent.name != run["run_id"]:
                raise ValueError(f"Matrix path disagrees with metadata: {folder}")

            evaluations = run["evaluation"]
            sweep = run["sweep"]
            methods = {entry["method"] for entry in sweep.values()}
            declared = run.get("strategy_names")
            if methods != set(STRATEGY_NAMES):
                raise ValueError(f"Unexpected matrix strategy roster: {sorted(methods)}")
            if declared is not None and (set(declared) != methods or len(declared) != len(methods)):
                raise ValueError(f"Declared matrix strategies differ from sweep: {declared}")

            expected_sweep = {
                f"{method}_int{bits}"
                for method in methods
                for bits in run["config"]["quantization"]["bits"]
            }
            if set(sweep) != expected_sweep or any(
                key != f'{entry["method"]}_int{entry["bits"]}' for key, entry in sweep.items()
            ):
                raise ValueError(f"Incomplete or mislabeled sweep: {folder}")
            expected = expected_sweep | {"float16_storage", "fp32_reference"}
            if run["config"]["evaluation"].get("include_bfloat16_storage"):
                expected.add("bfloat16_storage")
            if set(evaluations) != expected:
                raise ValueError(f"Missing or unexpected matrix modes: {set(evaluations) ^ expected}")

            doc_tokens = [(d["doc_index"], d["tokens"]) for d in evaluations["fp32_reference"]["doc_stats"]]
            for name, evaluation in evaluations.items():
                if [(d["doc_index"], d["tokens"]) for d in evaluation["doc_stats"]] != doc_tokens:
                    raise ValueError(f"Unmatched document tokens for {name}")
            yield run, stage

    def collect_matrix(self) -> Iterator[dict[str, Any]]:
        """Các dòng ``ket_qua.csv`` của mọi lượt ``matrix``, đồng thời ghi CI ghép cặp."""
        for run, stage in self.matrix_runs():
            yield from self._emit_eval_table(run, stage, "matrix")
            output = self.config.path("results") / "matrix" / run["run_id"] / stage
            save_table(output / "paired_ci.csv", matrix_intervals(run, self.config["analysis"]))

    def __repr__(self) -> str:
        """Tên lớp và thư mục bản lưu."""
        return f"ResultReporter(root={self.config.root.name!r})"


def _same_conditions(run: dict, reference: dict[int, dict]) -> dict:
    """Số tài liệu, số token, và NLL FP32 từng tài liệu lệch lượt ma trận nhiều nhất bao nhiêu (tương đối).

    Ba ô trống nếu bản lưu không có NLL từng tài liệu; ``fp32_gap`` trống nếu lượt đó đo tập tài liệu khác (chạy thử, tập validation).
    """
    score = (run.get("evaluation") or {}).get("fp32_reference") or {}
    here = {d["doc_index"]: d for d in score.get("doc_stats", ())}
    if not here:
        return dict(documents="", tokens="", fp32_gap="")
    same = here.keys() == reference.keys() and all(here[k]["tokens"] == d["tokens"] for k, d in reference.items())
    gap = max(abs(here[k]["nll"] - d["nll"]) / d["nll"] for k, d in reference.items()) if same else ""
    return dict(documents=len(here), tokens=sum(d["tokens"] for d in here.values()), fp32_gap=gap)


def gpu_runs(config: Config) -> list[dict]:
    """Số giây GPU, phần cứng và điều kiện chấm của từng bản lưu, để thời gian và tính đồng nhất trong báo cáo có nguồn."""
    rows = []
    matrix = read_json(next(iter(sorted(config.path("snapshots").glob("matrix/*/full/matrix.json")))))
    reference = {d["doc_index"]: d for d in matrix["evaluation"]["fp32_reference"]["doc_stats"]}
    for manifest in sorted(config.path("snapshots").rglob("*manifest.json")):
        verify_inventory(manifest.parent, read_json(manifest)["files"])
        for name in read_json(manifest)["files"]:
            if not name.endswith(".json"):  # CSV của lượt đo thời gian CPU
                continue
            run = read_json(manifest.parent / name)
            seconds = run.get("gpu_function_seconds", run.get("elapsed_gpu_function_s"))
            if seconds is not None:
                rows.append(dict(snapshot=(manifest.parent / name).relative_to(config.path("snapshots")).as_posix(),
                                 run_id=run.get("run_id", ""), pilot=run.get("pilot", ""), gpu=run.get("gpu", ""),
                                 gpu_function_seconds=seconds, **_same_conditions(run, reference)))
    return rows


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/matrix/<lượt>/`` và ``results/gpu_runs.csv``; trả các dòng của ``ket_qua.csv``."""
    reporter = ResultReporter(config)
    rows = list(reporter.collect_matrix())
    save_table(config.path("results") / "gpu_runs.csv", gpu_runs(config))
    return {"rows": rows}
