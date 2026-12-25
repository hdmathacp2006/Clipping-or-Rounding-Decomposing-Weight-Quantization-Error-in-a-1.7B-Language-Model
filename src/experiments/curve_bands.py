"""Dải P10–P90 của đường cong MSE theo ngưỡng trên nhiều ma trận, và hàm vẽ dải đó (hình chính của báo cáo)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


GRANULARITY = {"tensor": "Per-tensor", "group": "Group128", "group_asym": "Group128Asym", "sinq": "SINQ128"}


def sigmas(blocks) -> dict[str, float]:
    """Độ lệch chuẩn của từng khối, theo tên tensor."""
    return {meta["tensor"]: float(values.std()) for meta, values in blocks}


def curve_bands(curves, sigma: dict[str, float]):
    """P10, P50, P90 trên các tensor của mỗi loại MSE, đã chia cho phương sai σ² của khối."""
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
    """Vẽ trung vị MSE/σ² của từng nguồn sai số cùng dải P10–P90; vạch đứng là phân vị tối ưu."""
    from matplotlib import pyplot as plt

    series = (("mse_clip", "Cắt", "#257de0", "o"), ("mse_round", "Làm tròn", "#f47230", "s"),
              ("mse_total", "Tổng", "#191919", ""))
    bits_values = sorted({r["bits"] for r in bands})
    methods = [name for name in GRANULARITY if any(r["granularity"] == name for r in bands)]
    # Vẽ đúng bề rộng lúc in (178 mm), nên cỡ chữ dưới đây là cỡ trên giấy.
    fig, axes = plt.subplots(len(bits_values), len(methods), figsize=(7.0, 2.2 * len(bits_values)),
                             squeeze=False, sharex=True, sharey="row")
    for row, bits in enumerate(bits_values):
        for axis, granularity in zip(axes[row], methods):
            rows = sorted((r for r in bands if (r["bits"], r["granularity"]) == (bits, granularity)),
                          key=lambda r: r["percentile"])
            xs = [100 * (1 - r["percentile"]) for r in rows]
            marked, last = [], np.inf  # lưới dày sẽ dính thành vệt: mỗi 1/3 bậc mười chỉ vẽ một dấu
            for index, x in enumerate(xs):
                if x == 0 or x < last / 2:
                    marked.append(index)
                    last = x
            for metric, label, color, marker in series:
                # MSE cắt ở P100 đúng bằng 0, trục log không vẽ được: bỏ điểm đó khỏi đa giác,
                # nếu không matplotlib tự bỏ đỉnh và để lại lỗ trên dải.
                band = [(x, r[f"{metric}_p10"], r[f"{metric}_p90"]) for x, r in zip(xs, rows) if r[f"{metric}_p10"] > 0]
                axis.fill_between(*zip(*band), color=color, alpha=0.13, linewidth=0)
                axis.plot(xs, [r[f"{metric}_p50"] for r in rows], marker=marker, markevery=marked, markersize=3, color=color,
                          linewidth=1.8 if metric == "mse_total" else 1.3, label=label)
            best = [r["percentile"] for r in minima if (r["bits"], r["granularity"]) == (bits, granularity)]
            p_star = float(np.median(best))
            axis.axvline(100 * (1 - p_star), color="#666666", linestyle=":", linewidth=1.2, label="Trung vị p*")
            axis.set_xscale("symlog", linthresh=0.001)
            axis.set_yscale("log", nonpositive="mask")
            axis.set_ylim(bottom=max(axis.get_ylim()[0], 1e-6))
            axis.invert_xaxis() if not axis.xaxis_inverted() else None
            axis.set_xlim(right=0)  # P100 ở x = 0; không có gì xa hơn
            axis.set_title(f"INT{bits} · {GRANULARITY[granularity]}\np* = P{100 * p_star:g}".replace(".", ","), fontsize=8)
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
