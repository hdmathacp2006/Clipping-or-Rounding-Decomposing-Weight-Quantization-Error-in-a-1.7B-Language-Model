"""Studies on the 21 contiguous Qwen blocks: rounding-error bounds, the main figure, the decision
table on real tensors, the k-weighted threshold rule, signal correlation of each error source and
asymmetric vs symmetric grids across group sizes.

Every function takes ``blocks`` as returned by ``src.blocks.load_blocks``: ``(metadata, float64 values)``
where ``values`` is ``metadata["rows"]`` whole rows of the tensor, row-major.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.config import Config
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.strategies import ThresholdRequest, build_all_strategies

U64 = 2.0**-53  # unit roundoff of IEEE float64
U32 = 2.0**-24  # unit roundoff of IEEE float32
GRANULARITY = {"tensor": "Per-tensor", "group": "Group128", "group_asym": "Group128Asym"}


def gamma(n: int, u: float = U64) -> float:
    """Higham's gamma_n = n·u / (1 − n·u): bound on the relative error of an n-term float sum."""
    return n * u / (1 - n * u)


def identity_bound(row: dict) -> float:
    """Upper bound on |mse_total − (mse_clip + mse_round + mse_cross)| from float64 rounding alone.

    Each of the four sums has n terms; forming e = a − b and e² adds at most 3 roundings per term,
    and the final divisions and additions 5 more, so every computed MSE is within gamma_{n+10} of its
    exact value. The exact values satisfy the identity, hence the residual is at most gamma_{n+10}
    times the sum of the magnitudes; |mse_cross| <= 2·sqrt(mse_clip·mse_round) by Cauchy-Schwarz.
    """
    clip, rnd = float(row["mse_clip"]), float(row["mse_round"])
    magnitude = float(row["mse_total"]) + clip + rnd + 2 * math.sqrt(clip * rnd)
    return gamma(int(row["n"]) + 10) * magnitude


def identity_bounds(sources: dict[str, list[dict]]):
    """Residual of the SSE identity next to its float64 bound for every sweep row."""
    for source, rows in sources.items():
        for row in rows:
            bound = identity_bound(row)
            residual = float(row["identity_residual"])
            yield dict(source=source, case=row.get("case", row.get("tensor", "")), bits=int(row["bits"]),
                       granularity=row["granularity"], percentile=float(row["percentile"]), n=int(row["n"]),
                       identity_residual=residual, bound=bound, residual_over_bound=residual / bound if bound else 0.0)


def fp32_dequant_bounds(config: Config, blocks):
    """Model path restores ŵ in float32; MSE is measured on the float64 ŵ. Check |ŵ32 − ŵ64| <= 2u32·|ŵ64|.

    float32 restore = (code − z) · fl32(scale): the integer code is exact in float32, casting the scale
    and the product each round once, so the relative error is at most (1 + u)² − 1 = 2u + u².
    """
    group = config["quantization"]["group_size"]
    factor = 2 * U32 + U32**2
    for meta, values in blocks:
        for bits in config["quantization"]["bits"]:
            minmax = quantize_tensor(values, bits, float(np.max(np.abs(values))))
            sym, sym_scales = quantize_groupwise_numpy(values, bits, group)
            asym, asym_scales, zps = quantize_groupwise_asym(values, bits, group)
            restored32 = {
                "tensor": minmax.codes.astype(np.float32) * np.float32(minmax.scale),
                "group": (sym.codes.astype(np.float32).reshape(-1, group)
                          * sym_scales.astype(np.float32)[:, None]).ravel(),
                "group_asym": ((asym.codes.astype(np.float32).reshape(-1, group) - zps.astype(np.float32)[:, None])
                               * asym_scales.astype(np.float32)[:, None]).ravel(),
            }
            for granularity, result in (("tensor", minmax), ("group", sym), ("group_asym", asym)):
                r64 = np.asarray(result.restored, dtype=np.float64).ravel()
                r32 = restored32[granularity].astype(np.float64)
                diff = np.abs(r32 - r64)
                bound = factor * np.abs(r64)
                mse64 = float(np.mean((values - r64) ** 2))
                mse32 = float(np.mean((values - r32) ** 2))
                yield dict(tensor=meta["tensor"], bits=bits, granularity=granularity, n=values.size,
                           max_abs_diff=float(diff.max()), max_diff_over_bound=float(np.max(diff / np.where(bound > 0, bound, 1))),
                           violations=int(np.count_nonzero(diff > bound)), mse_fp64=mse64, mse_fp32=mse32,
                           mse_relative_change=abs(mse32 - mse64) / mse64)


def sigmas(blocks) -> dict[str, float]:
    return {meta["tensor"]: float(values.std()) for meta, values in blocks}


def curve_bands(curves, sigma: dict[str, float]):
    """Across the 21 tensors: P10/P50/P90 of each MSE normalised by the block variance σ²."""
    keys = sorted({(r["bits"], r["granularity"], r["percentile"]) for r in curves})
    for bits, granularity, percentile in keys:
        rows = [r for r in curves if (r["bits"], r["granularity"], r["percentile"]) == (bits, granularity, percentile)]
        out = dict(bits=bits, granularity=granularity, percentile=percentile, tensors=len(rows))
        for metric in ("mse_clip", "mse_round", "mse_total"):
            ratio = np.array([r[metric] / sigma[r["tensor"]] ** 2 for r in rows])
            out.update({f"{metric}_p10": float(np.quantile(ratio, 0.1)), f"{metric}_p50": float(np.median(ratio)),
                        f"{metric}_p90": float(np.quantile(ratio, 0.9))})
        yield out


def plot_bands(path: Path, bands, minima, scale: str = "σ²") -> None:
    """Main figure: median MSE/σ² of each source across 21 real tensors with a P10–P90 band."""
    from matplotlib import pyplot as plt

    series = (("mse_clip", "Cắt", "#257de0", "o"), ("mse_round", "Làm tròn", "#f47230", "s"),
              ("mse_total", "Tổng", "#191919", ""))
    bits_values = sorted({r["bits"] for r in bands})
    # Drawn at the printed width (178 mm), so font sizes below are the sizes on paper.
    fig, axes = plt.subplots(len(bits_values), len(GRANULARITY), figsize=(7.0, 2.2 * len(bits_values)),
                             squeeze=False, sharex=True, sharey="row")
    for row, bits in enumerate(bits_values):
        for axis, granularity in zip(axes[row], GRANULARITY):
            rows = sorted((r for r in bands if (r["bits"], r["granularity"]) == (bits, granularity)),
                          key=lambda r: r["percentile"])
            xs = [100 * (1 - r["percentile"]) for r in rows]
            for metric, label, color, marker in series:
                # Clipping MSE is exactly 0 at P100, which a log axis cannot draw: keep it out of the polygon,
                # otherwise matplotlib drops the vertex and leaves a hole in the band.
                band = [(x, r[f"{metric}_p10"], r[f"{metric}_p90"]) for x, r in zip(xs, rows) if r[f"{metric}_p10"] > 0]
                axis.fill_between(*zip(*band), color=color, alpha=0.13, linewidth=0)
                axis.plot(xs, [r[f"{metric}_p50"] for r in rows], marker=marker, markersize=3, color=color,
                          linewidth=1.8 if metric == "mse_total" else 1.3, label=label)
            best = [r["percentile"] for r in minima if (r["bits"], r["granularity"]) == (bits, granularity)]
            p_star = float(np.median(best))
            axis.axvline(100 * (1 - p_star), color="#666666", linestyle=":", linewidth=1.2, label="Trung vị p*")
            axis.set_xscale("symlog", linthresh=0.001)
            axis.set_yscale("log", nonpositive="mask")
            axis.set_ylim(bottom=max(axis.get_ylim()[0], 1e-6))
            axis.invert_xaxis() if not axis.xaxis_inverted() else None
            axis.set_xlim(right=0)  # P100 is x = 0; nothing lies beyond it
            axis.set_title(f"INT{bits} · {GRANULARITY[granularity]} · p* = P{100 * p_star:g}".replace(".", ","), fontsize=8)
            axis.tick_params(labelsize=7.5)
            axis.grid(True, color="#e6e6e6", linewidth=0.5)
            axis.spines[["top", "right"]].set_visible(False)
        axes[row][0].set_ylabel(f"MSE / {scale}", fontsize=8.5)
    fig.supxlabel("Phần trăm |w| nằm trên ngưỡng, 100·(1 − p); bên phải là P100", fontsize=8.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=8.5, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=0.5)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def table_choice(amplitude: float, pg4: float, rule: dict) -> str:
    """Row of the report's decision table (§6.1) a tensor falls in; ``rule`` is ``config["a3"]["decision_rule"]``."""
    if amplitude >= rule["asym_amplitude"]:
        return "group128_asym"  # row "8σ outliers": Group128Asym, then Group128
    if pg4 <= rule["group_pg_max"]:
        return "group128_quant"  # row "4σ, pG <= 0.5"
    if pg4 >= rule["aciq_pg_min"]:
        return "aciq_laplace"  # row "4σ, pG >= 2"
    return "uncertain"  # row "4σ, pG = 1": not separable


def group_off_centre(values: np.ndarray, group: int) -> np.ndarray:
    """|max w + min w| / (max w − min w) of each group (0 for a constant group), as in E9."""
    w = values.reshape(-1, group)
    hi, lo = w.max(axis=1), w.min(axis=1)
    span = hi - lo
    return np.divide(np.abs(hi + lo), span, out=np.zeros_like(span), where=span > 0)


def posthoc_choice(off_centre: float, amplitude: float, pg4: float, threshold: float, rule: dict) -> str:
    """POST-HOC rule (fitted after E4): Group128Asym if the block off-centre reaches ``threshold``, else the table."""
    return "group128_asym" if off_centre >= threshold else table_choice(amplitude, pg4, rule)


def fit_off_centre_threshold(rows: list[dict], rule: dict) -> float:
    """Largest observed off-centre whose rule hits the most measured winners on ``rows`` (fit blocks only)."""
    def hits(t: float) -> int:
        return sum(posthoc_choice(r["off_centre"], r["max_abs_over_sigma"], r["pG_ge_4sigma"], t, rule) in r["winners"]
                   for r in rows)

    candidates = sorted({r["off_centre"] for r in rows})
    best = max(map(hits, candidates))
    return max(t for t in candidates if hits(t) == best)


def predicted_asym_ratio(off_centre, bits: int):
    """MSE_asym / MSE_sym of a group from its off-centre d, by step size alone.

    The symmetric step is max|w| / Q with Q = 2^(b-1) - 1 and the asymmetric step (hi - lo) / (2^b - 1).
    With d = |hi + lo| / (hi - lo), hi - lo = 2 max|w| / (1 + d), and MSE is proportional to step^2.
    """
    return (2 * ((1 << (bits - 1)) - 1) / ((1 << bits) - 1) / (1 + off_centre)) ** 2


def bit_penalty(group: int) -> float:
    """MSE factor bought by 8/G extra bits (the uint8 zero-point) at 6.02 dB per bit."""
    return 2.0 ** (-2 * 8 / group)


def switch_point(bits: int, group: int) -> float:
    """Off-centre at which Asym repays its zero-point: predicted ratio = bit_penalty (0 if Asym always does)."""
    return max(0.0, float(np.sqrt(predicted_asym_ratio(0.0, bits) / bit_penalty(group)) - 1))


def switch_sweep(config: Config, blocks) -> list[dict]:
    """Counter-experiment for the switching trait: real groups whose off-centre is set to d, everything else kept.

    In each group the side holding the largest |w| is untouched and the other side is rescaled so that its
    extreme is (1 - d) / (1 + d) of the peak. Asym should stop repaying its zero-point below ``switch_point``.
    """
    group, study = config["quantization"]["group_size"], config["a3"]["switch_sweep"]
    rows = []
    for d in study["off_centre"]:
        for meta, values in blocks:
            w = values[: study["groups"] * group].reshape(-1, group)
            w = np.where((w.max(axis=1) >= -w.min(axis=1))[:, None], w, -w)  # largest |w| on the positive side
            low = -w.min(axis=1, keepdims=True)
            keep = low[:, 0] > 0
            w, low = w[keep], low[keep]
            target = w.max(axis=1, keepdims=True) * (1 - d) / (1 + d)
            moved = np.where(w < 0, w * target / low, w).ravel()
            for bits in config["quantization"]["bits"]:
                sym = quantize_groupwise_numpy(moved, bits, group)[0].breakdown.mse_total
                asym = quantize_groupwise_asym(moved, bits, group)[0].breakdown.mse_total
                rows.append(dict(tensor=meta["tensor"], bits=bits, off_centre=d, groups=len(w), mse_sym=sym, mse_asym=asym,
                                 asym_over_sym=asym / sym, predicted=predicted_asym_ratio(d, bits),
                                 asym_pays_back=asym / sym < bit_penalty(group)))
    return rows


def switch_summary(config: Config, rows: list[dict]) -> list[dict]:
    group = config["quantization"]["group_size"]
    out = []
    for bits, d in dict.fromkeys((r["bits"], r["off_centre"]) for r in rows):
        ratio = np.array([r["asym_over_sym"] for r in rows if (r["bits"], r["off_centre"]) == (bits, d)])
        out.append(dict(bits=bits, off_centre=d, blocks=ratio.size, median_ratio=float(np.median(ratio)),
                        min_ratio=float(ratio.min()), max_ratio=float(ratio.max()), predicted=predicted_asym_ratio(d, bits),
                        bit_penalty=bit_penalty(group), switch_point=switch_point(bits, group),
                        blocks_paying_back=int((ratio < bit_penalty(group)).sum())))
    return out


def decision_on_blocks(config: Config, blocks, traits):
    """Apply the decision table to each real block and compare with the measured MSE winner (INT4)."""
    bits = config["a3"]["decision_bits"]
    strategies = build_all_strategies(config["quantization"])
    trait = {r["tensor"]: r for r in traits}
    for meta, values in blocks:
        mse = {name: s.quantize(ThresholdRequest(values, bits)).breakdown.mse_total for name, s in strategies.items()}
        ranked = sorted(mse, key=mse.get)
        t = trait[meta["tensor"]]
        chosen = table_choice(t["block_max_abs_over_sigma"], t["pG_ge_4sigma"], config["a3"]["decision_rule"])
        yield dict(tensor=meta["tensor"], projection=meta["projection"], bits=bits,
                   max_abs_over_sigma=t["block_max_abs_over_sigma"], pG_ge_4sigma=t["pG_ge_4sigma"],
                   table_choice=chosen, measured_winner=ranked[0], runner_up=ranked[1],
                   match=chosen == ranked[0], choice_rank=ranked.index(chosen) + 1 if chosen in mse else "",
                   **{f"mse_{name}": value for name, value in mse.items()})


def k_rule(config: Config, curves, contrasts):
    """Pick p minimising k·mse_clip + mse_round + mse_cross per tensor, with k measured on the model.

    k = k_clip/k_round comes from ``source_contrasts.csv`` (GPU, paired CI) for the same grid; the rule
    is evaluated at the point estimate and both CI ends. k = 1 reproduces the plain MSE minimum.
    """
    rule = config["a3"]["k_rule"]
    measured = {r["contrast"]: r for r in contrasts}
    for label, granularity in rule["sources"].items():
        for bits in config["quantization"]["bits"]:
            ratio = measured.get(f"{label} INT{bits}: k_clip/k_round")
            if ratio is None:
                continue
            extra = measured[f"{label} INT{bits}: dnll(full) - dnll(clip) - dnll(round)"]
            ks = {"mse_min": 1.0, "k_low": float(ratio["low"]), "k_point": float(ratio["point"]),
                  "k_high": float(ratio["high"])}
            rows = [r for r in curves if (r["bits"], r["granularity"]) == (bits, granularity)]
            for which, k in ks.items():
                best = {}
                for r in rows:
                    score = k * r["mse_clip"] + r["mse_round"] + r["mse_cross"]
                    if r["tensor"] not in best or score < best[r["tensor"]][0]:
                        best[r["tensor"]] = (score, r["percentile"])
                p = np.array([v[1] for v in best.values()])
                yield dict(source=label, granularity=granularity, bits=bits, k_choice=which, k=k,
                           tensors=p.size, median_p=float(np.median(p)), min_p=float(p.min()), max_p=float(p.max()),
                           share_p100=float(np.mean(p == 1.0)),
                           superadditive_dnll=float(extra["point"]))


def signal_correlation(config: Config, blocks):
    """Does each error source move layer outputs along the signal W·x, and do the two sources interact?

    With probe inputs x ~ N(0, I): y = W·x, y_c = E_c·x, y_r = E_r·x. corr(y_c, y) > 0 means the
    clipping error systematically shrinks the output toward zero; a source with signal-independent
    error gives corr ≈ 0. R = Σ(y_c + y_r)² / (Σy_c² + Σy_r²) is the interaction of the two sources in
    one linear layer (R = 1: additive); its expectation is 1 + 2Σe_c·e_r / (Σe_c² + Σe_r²).
    """
    settings = config["a3"]["signal_probes"]
    group = config["quantization"]["group_size"]
    aciq = build_all_strategies(config["quantization"])["aciq_laplace"]
    rng = np.random.default_rng(settings["seed"])
    for meta, values in blocks:
        rows = meta["rows"]
        weights = values.reshape(rows, -1)
        probes = rng.standard_normal((weights.shape[1], settings["count"]))
        signal = weights @ probes
        for bits in config["quantization"]["bits"]:
            variants = {
                "aciq_laplace": _sources_tensor(values, bits, aciq.select(ThresholdRequest(values, bits))),
                "group128_p9975": _sources_group(values, bits, group, settings["group_percentile"]),
            }
            for method, (e_clip, e_round, clipped) in variants.items():
                y_c = e_clip.reshape(rows, -1) @ probes
                y_r = e_round.reshape(rows, -1) @ probes
                energy = float(np.sum(y_c**2) + np.sum(y_r**2))
                yield dict(tensor=meta["tensor"], bits=bits, method=method, clip_fraction=float(np.mean(clipped)),
                           mse_clip=float(np.mean(e_clip**2)), mse_round=float(np.mean(e_round**2)),
                           corr_output_clip=_corr(y_c, signal), corr_output_round=_corr(y_r, signal),
                           corr_weight_clip=_corr(e_clip, values), corr_weight_round=_corr(e_round, values),
                           elementwise_cross=float(np.sum(e_clip * e_round)),
                           interaction_ratio=float(np.sum((y_c + y_r) ** 2)) / energy if energy else 1.0)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _sources_tensor(values, bits, threshold):
    result = quantize_tensor(values, bits, threshold)
    clipped = np.clip(values, -threshold, threshold)
    return values - clipped, clipped - result.restored, np.abs(values) > threshold


def _sources_group(values, bits, group, percentile):
    result, scales = quantize_groupwise_numpy(values, bits, group, percentile=percentile)
    bound = np.repeat(scales * ((1 << (bits - 1)) - 1), group)[: values.size]
    clipped = np.clip(values, -bound, bound)
    return values - clipped, clipped - result.restored, np.abs(values) > bound


def signal_summary(rows):
    keys = sorted({(r["method"], r["bits"]) for r in rows})
    for method, bits in keys:
        subset = [r for r in rows if (r["method"], r["bits"]) == (method, bits)]
        out = dict(method=method, bits=bits, tensors=len(subset))
        for metric in ("clip_fraction", "corr_output_clip", "corr_output_round", "corr_weight_clip",
                       "corr_weight_round", "interaction_ratio"):
            values = np.array([r[metric] for r in subset])
            out.update({f"{metric}_median": float(np.median(values)), f"{metric}_min": float(values.min()),
                        f"{metric}_max": float(values.max())})
        yield out


def group_size_grids(config: Config, blocks, sigma):
    """Symmetric vs asymmetric Group-G on real contiguous groups: MSE, ratio and storage bits per weight."""
    for meta, values in blocks:
        for bits in config["quantization"]["bits"]:
            for g in config["a3"]["group_sizes"]:
                sym = quantize_groupwise_numpy(values, bits, g)[0].breakdown.mse_total
                asym = quantize_groupwise_asym(values, bits, g)[0].breakdown.mse_total
                yield dict(tensor=meta["tensor"], projection=meta["projection"], bits=bits, group_size=g,
                           mse_sym=sym, mse_asym=asym, asym_over_sym=asym / sym,
                           sym_bits_per_weight=bits + 32 / g, asym_bits_per_weight=bits + 40 / g,
                           sym_mse_over_var=sym / sigma[meta["tensor"]] ** 2,
                           asym_mse_over_var=asym / sigma[meta["tensor"]] ** 2)


def group_grid_summary(rows):
    keys = sorted({(r["bits"], r["group_size"]) for r in rows})
    for bits, g in keys:
        subset = [r for r in rows if (r["bits"], r["group_size"]) == (bits, g)]
        ratio = np.array([r["asym_over_sym"] for r in subset])
        yield dict(bits=bits, group_size=g, tensors=len(subset), sym_bits_per_weight=subset[0]["sym_bits_per_weight"],
                   asym_bits_per_weight=subset[0]["asym_bits_per_weight"],
                   median_sym_mse_over_var=float(np.median([r["sym_mse_over_var"] for r in subset])),
                   median_asym_mse_over_var=float(np.median([r["asym_mse_over_var"] for r in subset])),
                   median_asym_over_sym=float(np.median(ratio)), min_asym_over_sym=float(ratio.min()),
                   max_asym_over_sym=float(ratio.max()), asym_better_share=float(np.mean(ratio < 1)))


def plot_group_grids(path: Path, summary) -> None:
    """Storage–error trade-off of both grids on real groups (median over 21 tensors)."""
    from matplotlib import pyplot as plt

    bits_values = sorted({r["bits"] for r in summary})
    fig, axes = plt.subplots(1, len(bits_values), figsize=(5.2 * len(bits_values), 4), squeeze=False)
    for axis, bits in zip(axes[0], bits_values):
        rows = sorted((r for r in summary if r["bits"] == bits), key=lambda r: r["group_size"])
        for grid, label in (("sym", "Group-G symmetric"), ("asym", "Group-G asymmetric")):
            xs = [r[f"{grid}_bits_per_weight"] for r in rows]
            ys = [r[f"median_{grid}_mse_over_var"] for r in rows]
            axis.plot(xs, ys, "o-", label=label)
            for x, y, r in zip(xs, ys, rows):
                axis.annotate(f'G={r["group_size"]}', (x, y), fontsize=7, textcoords="offset points", xytext=(3, 3))
        axis.set_yscale("log")
        axis.set(xlabel="Stored bits per weight (FP32 scale, + uint8 zero-point)", ylabel="Median MSE / σ²",
                 title=f"INT{bits}, 21 contiguous blocks")
        axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
