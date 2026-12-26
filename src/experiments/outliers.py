"""Ngoại lai dày đến đâu thì chia nhóm hết lợi, zero-point giúp gì khi lưới lệch, và lưu FP32 mất bao nhiêu?

Đầu vào: dữ liệu tổng hợp có seed và mẫu ``k_proj``.
Đầu ra: ``results/a3/outlier_reversal_runs.csv``, ``outlier_reversal_summary.csv``, ``midpoint_shift.csv``, ``float_storage.csv`` và một hình.
Phụ trách: TV4.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only outliers``
"""
from __future__ import annotations

import math

import numpy as np

from src.core.config import Config
from src.core.uncertainty import interval
from src.quant.quantize import bfloat16_bits, quantize_groupwise_asym, quantize_groupwise_numpy
from src.quant.strategies import build_all_strategies
from src.quant.strategy import ThresholdRequest
from src.core.io import save_tables
from src.experiments.fixture import fixture


def outlier_density(config: Config) -> tuple[list[dict], list[dict]]:
    """Thí nghiệm nghịch: tăng số ngoại lai trong mỗi nhóm cho tới khi Group128 hết hơn MinMax; ghép cặp theo seed."""
    settings = config["a3"]
    methods = build_all_strategies(config["quantization"])
    n, bits = settings["regime_size"], settings["decision_bits"]
    seeds = range(settings["regime_seed"], settings["regime_seed"] + settings["regime_repeats"])
    samples = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        clean = rng.laplace(0.0, 1 / math.sqrt(2), n)
        order, signs = rng.permutation(n), rng.choice([-1, 1], n)
        sigma = clean.std()
        for severity in settings["reversal_severities"]:
            for fraction in settings["reversal_fractions"]:
                indices = order[:round(n * fraction)]
                data = clean.copy()
                data[indices] = severity * sigma * signs[:indices.size]
                flags = np.zeros(n, dtype=bool)
                flags[indices] = True
                request = ThresholdRequest(data, bits)
                minmax = methods["minmax"].quantize(request).breakdown.mse_total
                for group_size in settings["reversal_group_sizes"]:
                    symmetric, _ = quantize_groupwise_numpy(data, bits, group_size)
                    asymmetric, _, _ = quantize_groupwise_asym(data, bits, group_size)
                    occupied_fraction = float(np.logical_or.reduceat(flags, np.arange(0, n, group_size)).mean())
                    samples.append(dict(seed=seed, bits=bits, group_size=group_size, severity=severity,
                                        p=indices.size / n, p_times_group=indices.size * group_size / n,
                                        groups_hit=occupied_fraction, minmax=minmax, group128_quant=symmetric.breakdown.mse_total,
                                        group128_asym=asymmetric.breakdown.mse_total,
                                        sym_clip=symmetric.breakdown.mse_clip, sym_round=symmetric.breakdown.mse_round,
                                        asym_clip=asymmetric.breakdown.mse_clip, asym_round=asymmetric.breakdown.mse_round))

    by_design: dict[tuple[float, float, int], list[dict]] = {}
    for row in samples:
        by_design.setdefault((row["severity"], row["p"], row["group_size"]), []).append(row)
    summaries = []
    analysis = config["analysis"]
    for (severity, p, size), runs in sorted(by_design.items()):
        for method in ("group128_quant", "group128_asym"):
            first = np.array([r[method] for r in runs])
            minmax = np.array([r["minmax"] for r in runs])
            point, low, high = interval(
                first - minmax, np.ones(first.size), analysis, np.random.default_rng(analysis["bootstrap_seed"])
            )
            # tỉ số hai MSE trung bình, bốc lại seed theo cặp: CI này mới so được với mức hòa vốn
            ratio, ratio_low, ratio_high = interval(first, minmax, analysis, np.random.default_rng(analysis["bootstrap_seed"]))
            summaries.append(dict(severity=severity, p=p, group_size=size, p_times_group=p * size,
                                  groups_hit=np.mean([r["groups_hit"] for r in runs]), seeds=len(runs),
                                  method=method, method_mse=first.mean(), minmax_mse=minmax.mean(),
                                  delta_vs_minmax=point, ci_low=low, ci_high=high,
                                  saved_share=1 - ratio, saved_low=1 - ratio_high, saved_high=1 - ratio_low,
                                  # thêm b bit thì MSE giảm 4^-b: đó là mức mà scale (và zero-point) phải bù
                                  break_even_share=1 - 4 ** (-(32 if method == "group128_quant" else 40) / size)))
    return samples, summaries


def midpoint_study(config: Config) -> list[dict]:
    """Dời một lưới INT4 chính xác ra khỏi 0, giữ nguyên độ rộng và số trọng số ở mỗi mức."""
    size = config["quantization"]["group_size"]
    center_offsets = config["a3"]["center_shifts"]
    values = np.resize(np.arange(-7, 8), size) / 7
    rows = []
    for shift in center_offsets:
        shifted = values + shift
        sym, _ = quantize_groupwise_numpy(shifted, 4, size)
        asym, _, zps = quantize_groupwise_asym(shifted, 4, size)
        lo, hi = float(shifted.min()), float(shifted.max())
        affine_mse = {}
        for intervals in (14, 15):
            step = (hi - lo) / intervals
            restored = lo + np.rint((shifted - lo) / step) * step
            affine_mse[intervals] = np.mean((shifted - restored) ** 2)
        rows.append(dict(shift=shift, group_size=size, midrange_over_span=abs(shift) / np.ptp(shifted),
                         zero_point=int(zps[0]), affine_mse_15_codes=affine_mse[14],
                         affine_mse_16_codes=affine_mse[15], symmetric_mse=sym.breakdown.mse_total,
                         asymmetric_mse=asym.breakdown.mse_total, delta_mse=asym.breakdown.mse_total - sym.breakdown.mse_total,
                         asymmetric_clip=asym.breakdown.mse_clip, asymmetric_round=asym.breakdown.mse_round))
    return rows


def format_study(values: np.ndarray) -> list[dict]:
    """Khôi phục FP32 so với cận làm tròn của từng trọng số."""
    fixture = values.astype("<f4")
    with np.errstate(over="ignore"):
        stress = np.array([2**-25, 2**-24, 2**-14, 1 + 2**-11, 1 + 2**-8, 65504, 65536], dtype="<f4")
    rows = []
    for case, data in (("fixture", fixture), ("stress", stress)):
        bfloat16 = (bfloat16_bits(data).astype("<u4") << 16).view("<f4")
        with np.errstate(over="ignore"):
            float16 = data.astype(np.float16).astype(np.float32)
        for label, restored, significand, min_exp, max_finite in (
            ("float16_storage", float16, 11, -14, 65504.0),
            ("bfloat16_storage", bfloat16, 8, -126, (2.0 - 2.0 ** -7) * 2.0**127),
        ):
            finite = np.isfinite(restored)
            error = np.abs(data.astype(np.float64) - restored.astype(np.float64))
            unit = 2.0 ** -significand
            abs_bound = np.maximum(unit * np.abs(data.astype(np.float64)), 2.0 ** (min_exp - significand))
            rows.append(dict(case=case, method=label, n=data.size, unit_roundoff=unit, machine_epsilon=2 * unit,
                             max_finite=max_finite, max_abs_input=float(np.abs(data).max()),
                             total_overflow=int((~finite).sum()), changed=int(np.count_nonzero(restored != data)),
                             mse_finite=np.mean(error[finite] ** 2), max_abs_error_finite=error[finite].max(),
                             max_bound_fraction=(error[finite] / abs_bound[finite]).max(),
                             bound_violations=int(np.count_nonzero(error[finite] > abs_bound[finite]))))
    return rows


def plot_reversal(folder, summaries):
    """ΔMSE theo mật độ ngoại lai kèm CI bootstrap ghép cặp, mỗi biên độ một khung."""
    from matplotlib import pyplot as plt

    severities = sorted({row["severity"] for row in summaries})
    figure, axes = plt.subplots(1, len(severities), figsize=(5 * len(severities), 4), squeeze=False)
    for axis, severity in zip(axes[0], severities):
        for size in sorted({row["group_size"] for row in summaries}):
            rows = [r for r in summaries if (r["severity"], r["group_size"], r["method"]) == (severity, size, "group128_quant")]
            base = np.array([r["minmax_mse"] for r in rows])
            delta = np.array([r["delta_vs_minmax"] for r in rows]) / base
            errors = [delta - [r["ci_low"] for r in rows] / base, [r["ci_high"] for r in rows] / base - delta]
            axis.errorbar([r["p_times_group"] for r in rows], delta, yerr=errors, fmt="o-", capsize=3, label=f"G={size}")
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set_xscale("symlog", linthresh=0.1)
        # pG >= 0: bỏ nửa âm trống của trục symlog, chừa chỗ cho pG lớn nhất.
        axis.set_xlim(0, 1.6 * max(r["p_times_group"] for r in summaries))
        axis.set(title=f"Outlier amplitude {severity}σ (95% CI)", xlabel="pG (symlog)", ylabel="MSE(Group) / MSE(MinMax) − 1")
        axis.legend()
    figure.tight_layout()
    figure.savefig(folder / "outlier_reversal.png", dpi=160)
    plt.close(figure)


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi bốn bảng của thí nghiệm nghịch và hình ``outlier_reversal.png`` vào ``results/a3``."""
    folder = config.path("results") / "a3"
    samples, summaries = outlier_density(config)
    save_tables(folder, {"outlier_reversal_runs": samples, "outlier_reversal_summary": summaries,
                         "midpoint_shift": midpoint_study(config), "float_storage": format_study(fixture(config))})
    plot_reversal(folder, summaries)
    return {}
