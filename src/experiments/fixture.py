"""Trên mẫu ``k_proj`` thật, ngưỡng nào cho MSE thấp nhất, và phần cắt hay phần làm tròn lớn hơn?

Đầu vào: ``data/fixture`` (mẫu trọng số của một ma trận ``k_proj``, kiểm SHA-256).
Đầu ra: ``results/a3/percentile_sweep.csv``, ``threshold_minima.csv``, ``threshold_uncertainty.csv``, ``method_comparison.csv``,
``group_size_sweep.csv``, ``fixture_traits.csv`` và hai hình.
Phụ trách: TV1.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only fixture``
"""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.core.config import Config
from src.core.io import read_json, save_tables, sha256_file
from src.core.synthetic import SyntheticGenerator
from src.quant.ops_numpy import NUMPY_OPS
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.quant.strategies import build_rowwise_strategies
from src.quant.strategy import ThresholdRequest


def fixture(config: Config) -> np.ndarray:
    """Mẫu trọng số ``k_proj`` dạng FP64, sau khi kiểm SHA-256."""
    folder = config.path("fixture")
    source = read_json(folder / "parent.json")
    weights = folder / "weights.npy"
    if (
        source["revision"] != config["model"]["revision"]
        or source["model"] != config["model"]["repo"]
        or source["sample_npy_sha256"] != sha256_file(weights)
    ):
        raise ValueError("Fixture provenance mismatch")
    return np.load(weights, allow_pickle=False).astype(np.float64).ravel()


def case_arrays(values: np.ndarray, multiplier: float) -> dict[str, np.ndarray]:
    """``{"original", "outlier"}``: mẫu gốc và bản có phần tử lớn nhất nhân ``multiplier``."""
    return SyntheticGenerator.with_outlier_spike(values, multiplier)


def measure_fixture(config: Config, values: np.ndarray):
    """MSE của ba phương án không cần đủ cột, trên cả hai mẫu và mọi số bit."""
    settings = config["quantization"]
    methods = build_rowwise_strategies(settings)  # mẫu lấy cách quãng, không có trọn cột nào
    problem_cases = case_arrays(values, config["fixture_study"]["outlier_multiplier"])
    for case, tensor in problem_cases.items():
        for bits in settings["bits"]:
            request = ThresholdRequest(tensor, bits)
            for name, strategy in methods.items():
                quantized = strategy.quantize(request)
                yield dict(
                    case=case,
                    bits=bits,
                    method=name,
                    threshold=quantized.threshold,
                    mean_scale=quantized.scale,
                    zero_code_fraction=float(np.mean(quantized.restored == 0)),
                    **quantized.breakdown.to_row(),
                )


def percentile_curves(config: Config, values: np.ndarray):
    """MSE cắt, làm tròn và tổng ở mỗi phân vị, theo số bit và kiểu chia nhóm."""
    q = config["quantization"]
    group_size = min(q["group_size"], values.size)
    for case, tensor in case_arrays(values, config["fixture_study"]["outlier_multiplier"]).items():
        for bits in q["bits"]:
            for percentile in sorted(set(q["percentiles"] + config["a3"]["refinement_percentiles"])):
                threshold = float(np.quantile(np.abs(tensor), percentile))
                per_tensor = quantize_tensor(tensor, bits, threshold)
                grouped, _ = quantize_groupwise_numpy(tensor, bits, group_size, percentile=percentile)
                asymmetric, _, _ = quantize_groupwise_asym(tensor, bits, group_size, percentile=percentile)
                for granularity, measured in (("tensor", per_tensor), ("group", grouped), ("group_asym", asymmetric)):
                    yield dict(
                        case=case,
                        bits=bits,
                        granularity=granularity,
                        percentile=percentile,
                        mean_threshold=measured.threshold,
                        mean_scale=measured.scale,
                        **measured.breakdown.to_row(),
                    )


def curve_minima(rows):
    """Điểm thấp nhất của từng đường cong, khóa là ``(mẫu, số bit, kiểu chia nhóm)``."""
    minima = {}
    for row in rows:
        key = (row["case"], row["bits"], row["granularity"])
        if key not in minima or row["mse_total"] < minima[key]["mse_total"]:
            minima[key] = row
    return minima


def group_size_sweep(config: Config, values: np.ndarray):
    """MSE và số bit mỗi trọng số theo cỡ nhóm G."""
    for bits in config["quantization"]["bits"]:
        for size in sorted(set(config["a3"]["group_sizes"] + [values.size])):
            measured, scales = quantize_groupwise_numpy(values, bits, size)
            stored_codes = NUMPY_OPS.pack_int4(measured.codes) if bits == 4 else measured.codes
            with TemporaryDirectory() as temp:
                payload = Path(temp) / "variant.npz"
                np.savez(
                    payload,
                    codes=stored_codes,
                    scales=scales.astype(np.float32),
                    shape=np.asarray(values.shape),
                    bits=bits,
                    group_size=size,
                )
                size_bytes = payload.stat().st_size
            yield dict(
                bits=bits,
                group_size=size,
                groups=scales.size,
                mean_scale=measured.scale,
                fixture_npz_bytes=size_bytes,
                bits_per_weight=8 * size_bytes / values.size,
                bits_per_weight_fp32_scales=bits + 32 * scales.size / values.size,
                bits_per_weight_fp16_scales=bits + 16 * scales.size / values.size,
                **measured.breakdown.to_row(),
            )


def threshold_uncertainty(config: Config, values: np.ndarray, curves):
    """CI của phân vị tối ưu: bốc lại các hàng nguồn rồi tìm cực tiểu trên cùng lưới ngưỡng."""
    design = read_json(config.path("fixture") / "parent.json")
    width = design["shape"][-1]
    stride = design["sample_stride"]
    if width % stride or values.size != design["shape"][0] * (width // stride):
        raise ValueError("Fixture does not contain the same number of samples per source row")
    values_per_row = width // stride
    analysis = config["analysis"]
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    row_count = values.size // values_per_row
    weights = rng.multinomial(
        row_count, np.full(row_count, 1 / row_count), size=analysis["bootstrap_samples"]
    )
    alpha = (1 - analysis["confidence"]) / 2
    for bits in config["quantization"]["bits"]:
        thresholds = sorted(
            {
                r["mean_threshold"]
                for r in curves
                if (r["case"], r["bits"], r["granularity"]) == ("original", bits, "tensor")
            }
        )
        row_mse = []
        for threshold in thresholds:
            measured = quantize_tensor(values, bits, threshold)
            squared = (values - measured.restored) ** 2
            row_mse.append(squared.reshape(row_count, values_per_row).mean(axis=1))
        matrix = np.asarray(row_mse).T
        selections = np.asarray(thresholds)[(weights @ matrix).argmin(axis=1)]
        low, high = np.quantile(selections, [alpha, 1 - alpha])
        yield dict(
            bits=bits,
            rows=row_count,
            draws=weights.shape[0],
            confidence=analysis["confidence"],
            best_threshold=thresholds[int(matrix.mean(axis=0).argmin())],
            ci_low=low,
            ci_high=high,
            candidate_count=len(thresholds),
        )


def tensor_traits(name: str, values: np.ndarray, group_size: int, severities) -> dict:
    """Các đặc tính dùng trong bảng quyết định: biên độ, độ dày đuôi, mật độ ngoại lai."""
    sigma = float(values.std())
    centered = values - values.mean()
    row = dict(tensor=name, n=values.size, sigma=sigma,
               max_abs_over_sigma=float(np.abs(values).max()) / sigma,
               kurtosis=float(np.mean(centered**4) / np.mean(centered**2) ** 2))
    for severity in severities:
        fraction = float(np.mean(np.abs(values) >= severity * sigma))
        row[f"fraction_ge_{severity}sigma"] = fraction
        row[f"pG_ge_{severity}sigma"] = fraction * group_size
    return row


def plot_a3(folder: Path, curves, method_rows) -> None:
    """Đường cong ngưỡng INT4 và INT8, trục log để thấy cả hai nguồn sai số."""
    from matplotlib import pyplot as plt

    cases = sorted({row["bits"] for row in curves})
    fig, axes = plt.subplots(3, len(cases), figsize=(5 * len(cases), 11), squeeze=False)
    for index, bits in enumerate(cases):
        for axis, granularity in zip(axes[:, index], ("tensor", "group", "group_asym")):
            rows = [
                r
                for r in curves
                if (r["case"], r["bits"], r["granularity"]) == ("original", bits, granularity)
            ]
            best = min(rows, key=lambda r: r["mse_total"])
            # x = 100(1 - p): P100 ở 0, trục symlog giãn rộng vùng 99–100.
            xs = [100 * (1 - r["percentile"]) for r in rows]
            for metric, label in (("mse_clip", "Clipping"), ("mse_round", "Rounding"), ("mse_total", "Total")):
                axis.plot(xs, [r[metric] for r in rows], ".-", label=label)
            axis.scatter(
                100 * (1 - best["percentile"]),
                best["mse_total"],
                marker="*",
                s=120,
                color="black",
                label=f'Grid min P{100 * best["percentile"]:g}',
                zorder=5,
            )
            for row in method_rows:
                if row["case"] != "original" or row["bits"] != bits:
                    continue
                method_granularity = {"group128_quant": "group", "group128_asym": "group_asym"}.get(
                    row["method"], "tensor"
                )
                if method_granularity == granularity:
                    x = 100 * row["clip_fraction"] if granularity == "tensor" else 0.0
                    axis.scatter(x, row["mse_total"], label=row["method"], zorder=4)
            axis.set_xscale("symlog", linthresh=0.01)
            axis.set_yscale("log", nonpositive="mask")
            axis.invert_xaxis()
            axis.set_xlim(right=0)  # P100 ở x = 0; không có gì xa hơn
            axis.set(
                xlabel="100·(1 − p), percent of |w| above the threshold (symlog)",
                ylabel="Measured MSE (log)",
                title=f"INT{bits} | {granularity}",
            )
            axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "threshold_curves.png", dpi=150)
    plt.close(fig)


def plot_group_size_tradeoff(folder, group_rows):
    """Số bit lưu trữ so với MSE khi đổi cỡ nhóm ở INT4."""
    from matplotlib import pyplot as plt

    rows = [row for row in group_rows if row["bits"] == 4]
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.semilogy([row["bits_per_weight"] for row in rows], [row["mse_total"] for row in rows], "o-")
    for row in rows:
        axis.annotate(f'G={row["group_size"]}', (row["bits_per_weight"], row["mse_total"]),
                      textcoords="offset points", xytext=(4, 4))
    axis.set(xlabel="Measured NPZ bits per weight", ylabel="Weight MSE")
    axis.margins(x=0.12)
    figure.tight_layout()
    figure.savefig(folder / "group_size_tradeoff.png", dpi=160)
    plt.close(figure)


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/a3/percentile_sweep.csv`` và các bảng, hình của mẫu ``k_proj``; trả bảng so các phương án."""
    folder = config.path("results") / "a3"
    values = fixture(config)
    curves = list(percentile_curves(config, values))
    methods = list(measure_fixture(config, values))
    group_size, severities = config["quantization"]["group_size"], config["a3"]["reversal_severities"]
    cases = case_arrays(values, config["fixture_study"]["outlier_multiplier"])
    tables = {
        "percentile_sweep": curves,
        "threshold_minima": list(curve_minima(curves).values()),
        "threshold_uncertainty": list(threshold_uncertainty(config, values, curves)),
        "method_comparison": methods,
        "group_size_sweep": list(group_size_sweep(config, values)),
        "fixture_traits": [tensor_traits(case, tensor, group_size, severities) for case, tensor in cases.items()],
    }
    save_tables(folder, tables)
    plot_a3(folder, curves, methods)
    plot_group_size_tradeoff(folder, tables["group_size_sweep"])
    return {"methods": methods}
