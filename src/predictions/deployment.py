"""INT4 chạy thật có giữ đúng PPL không, và vì sao sai số đầu ra nhỏ hơn mà mô hình vẫn tệ hơn? Phát lại hai lượt GPU, chấm K1–K4, R1–R6.

Đầu vào: ``data/saved_runs/{int4_kernel,sensitivity}`` (mã GPU ở ``src/gpu``), ``report/du_doan_kernel_do_nhay.md``.
Đầu ra: ``results/a3/kernel_*.csv``, ``results/a3/sensitivity_*.csv``, ``results/a3/deployment_verdicts.csv``.
Phụ trách: TV4 (kernel INT4), TV1 (độ nhạy).
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only gpu_deployment``
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.config import Config
from src.core.io import read_json, read_numbers, save_tables, verify_inventory
from src.core.uncertainty import PairedDocuments, interval
from src.predictions.deployment_verdicts import score_deployment

KERNEL_METHODS = ("group128_quant", "group128_asym", "sinq128")
# Tên biến thể ở phép đo độ nhạy → tên ở lượt "riêng cắt, riêng làm tròn" và ở nghiên cứu P99,9
MEASURED_SOURCES = {"group128_p99.75": "group128_p9975_int4", "sinq128_p99.75": "sinq128_p9975_int4"}
MEASURED_FULL = {"group128_p100": "group128_quant_int4", "asym128_p100": "group128_asym_int4", "sinq128_p100": "sinq128_int4"}


def load_part(config: Config, name: str) -> dict:
    """Lượt đã lưu của thí nghiệm ``name``, sau khi kiểm SHA-256."""
    folder = config.path("snapshots") / config["deployment"][name]
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    return read_json(folder / f"{name}.json")


def main_run(results: Path, analysis: dict) -> Path:
    """Thư mục kết quả của lượt 11 cấu hình mà báo cáo dùng."""
    return results / analysis["coverage_snapshot"]


def kernel_quality(run: dict, results: Path, analysis: dict) -> list[dict]:
    """ΔNLL của từng mô hình chạy thật so với FP32 và so với BF16, đặt cạnh ΔNLL khôi phục về FP32 và dung lượng tệp."""
    evaluation = {("fp32_reference" if name == "fp32" else name): score for name, score in run["evaluation"].items()}
    paired, folder = PairedDocuments(evaluation, analysis), main_run(results, analysis)
    restored = {r["second"]: r["delta_nll_per_token"] for r in read_numbers(folder / "paired_ci.csv") if r["first"] == "fp32_reference"}
    stored = {r["method"]: r["model_weight_bytes"] for r in read_numbers(folder / "format_comparison.csv")}
    held = {r["model"]: r["held_bytes"] for r in run["timing"]}
    rows = []
    for name in ("bf16", *KERNEL_METHODS):
        (point, boot), (step, step_boot) = paired.gap(name), paired.gap(name, "bf16")
        saved = "bfloat16_storage" if name == "bf16" else f"{name}_int4"
        (low, high), (step_low, step_high) = paired.ci(boot), paired.ci(step_boot)
        rows.append(dict(model=name, ppl=evaluation[name]["ppl"], tokens=int(paired.tokens.sum()), dnll=float(point), dnll_low=low, dnll_high=high,
                         dnll_over_bf16=float(step), over_bf16_low=step_low, over_bf16_high=step_high, restored_dnll=restored[saved],
                         gap_to_restored=float(point) - restored[saved], held_bytes=held[name], file_bytes=stored[saved],
                         held_over_file=held[name] / stored[saved]))
    return rows


def kernel_speed(run: dict) -> list[dict]:
    """Trung vị, nhỏ nhất và lớn nhất qua các vòng của mọi phép bấm giờ; và tỉ số ghép theo vòng so với BF16 và Group128Asym."""
    series = {(task, r["model"], r["round"]): r[f"{task}_seconds"] for r in run["timing"] for task in ("prefill", "decode")}
    series.update({(f"matmul_{r['tokens']}", r["model"], r["round"]): r["seconds"] for r in run["matmul"]})
    rows = []
    for task, model in dict.fromkeys(key[:2] for key in series):
        rounds = [key[2] for key in series if key[:2] == (task, model)]
        values = np.array([series[task, model, k] for k in rounds])
        ratio = {base: float(np.median([series[task, model, k] / series[task, base, k] for k in rounds])) for base in ("bf16", "group128_asym")}
        rows.append(dict(task=task, model=model, rounds=len(rounds), median_seconds=float(np.median(values)), fastest=float(values.min()),
                         slowest=float(values.max()), over_bf16=ratio["bf16"], over_asym=ratio["group128_asym"]))
    return rows


def _measured(results: Path, analysis: dict) -> dict[tuple[str, str], float]:
    """ΔNLL đo trên mô hình của mọi ``(biến thể, nguồn)`` có trong các lượt trước."""
    pairs = {r["second"]: r["delta_nll_per_token"] for r in read_numbers(main_run(results, analysis) / "paired_ci.csv") if r["first"] == "fp32_reference"}
    found = {(label, "full"): pairs[name] for label, name in MEASURED_FULL.items()}
    curve = {r["variant"]: r["dnll"] for r in read_numbers(results / "a3/mechanism_variants.csv")}
    found["group128_p99.9", "full"] = curve["p99.9_full"]
    harm = {r["variant"]: r["dnll"] for r in read_numbers(results / "a3/source_harm.csv")}
    for label, name in MEASURED_SOURCES.items():
        for source, kind in (("clip", "clip_only"), ("round", "round_only"), ("full", "full")):
            found[label, source] = harm[f"{name}_{kind}"]
    return found


def sensitivity_variants(run: dict, results: Path, analysis: dict) -> list[dict]:
    """ΔNLL dự báo từ khai triển bậc hai của mọi biến thể: cả hai nguồn, riêng cắt, riêng làm tròn; CI theo tài liệu.

    ``second``: cộng 196 ma trận rồi mới bình phương, đúng công thức đã đăng ký. ``second_separate``: bình phương từng ma trận rồi cộng,
    bỏ tương tác giữa các ma trận nhưng ít nhiễu hơn.
    """
    true, sampled, moments = (np.array(run[key]) for key in ("window_true", "window_sampled", "moments"))
    documents, tokens = np.array(run["documents"]), np.array(run["tokens"], dtype=float)
    groups = [documents == d for d in dict.fromkeys(documents.tolist())]
    by_document = lambda values: np.array([values[g].sum() for g in groups])
    per_document, measured, rows = by_document(tokens), _measured(results, analysis), []
    index = {(c["label"], c["source"]): i for i, c in enumerate(run["columns"])}
    for label in dict.fromkeys(c["label"] for c in run["columns"]):
        clip, rounding = index[label, "clip"], index[label, "round"]
        for source, chosen in (("full", [clip, rounding]), ("clip", [clip]), ("round", [rounding])):
            first, second = true[:, chosen].sum(axis=1), sampled[:, chosen].sum(axis=1) ** 2 / 2
            rng = lambda: np.random.default_rng(analysis["bootstrap_seed"])  # cùng mẫu tài liệu cho mọi biến thể
            (one, one_low, one_high), (two, two_low, two_high), (total, low, high) = (
                interval(by_document(v), per_document, analysis, rng()) for v in (first, second, first + second))
            rows.append(dict(label=label, source=source, first=one, first_low=one_low, first_high=one_high, second=two, second_low=two_low,
                             second_high=two_high, predicted=total, predicted_low=low, predicted_high=high,
                             second_separate=float(moments[:, chosen][:, :, chosen].sum() / 2 / tokens.sum()),
                             measured=measured.get((label, source), "")))
    return rows


def sensitivity_tensors(run: dict) -> list[dict]:
    """Dự báo của riêng từng ma trận cho Group128 ở P100 và P99,9, và mức tăng giữa hai ngưỡng."""
    first, moments, total = np.array(run["first"]), np.array(run["moments"]), float(sum(run["tokens"]))
    index = {(c["label"], c["source"]): i for i, c in enumerate(run["columns"])}

    def predicted(label: str) -> np.ndarray:
        """Tổng hai số hạng của từng ma trận."""
        chosen = [index[label, "clip"], index[label, "round"]]
        return (first[:, chosen].sum(axis=1) + moments[:, chosen][:, :, chosen].sum(axis=(1, 2)) / 2) / total

    whole, clipped = predicted("group128_p100"), predicted("group128_p99.9")
    return [dict(tensor=name, layer=int(name.split(".")[2]), projection=name.split(".")[-2], p100=float(a), p999=float(b), increase=float(b - a))
            for name, a, b in zip(run["tensors"], whole, clipped, strict=True)]


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi các bảng và phán quyết; trả các mô hình INT4 chạy thật cho ``ket_qua.csv``."""
    results, analysis = config.path("results"), config["analysis"]
    kernel, sensitivity = load_part(config, "int4_kernel"), load_part(config, "sensitivity")
    tables = dict(kernel_quality=kernel_quality(kernel, results, analysis), kernel_speed=kernel_speed(kernel),
                  sensitivity_variants=sensitivity_variants(sensitivity, results, analysis), sensitivity_tensors=sensitivity_tensors(sensitivity))
    mse = {r["variant"]: r for r in read_numbers(results / "a3/source_harm.csv")}
    tables["deployment_verdicts"] = score_deployment(config["deployment_criteria"], tables, mse, MEASURED_SOURCES)
    save_tables(results / "a3", tables)
    return {"quality": tables["kernel_quality"], "speed": tables["kernel_speed"]}
