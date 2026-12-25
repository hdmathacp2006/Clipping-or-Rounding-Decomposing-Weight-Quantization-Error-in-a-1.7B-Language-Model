"""Hai hình của phép đo độ phức tạp, vẽ lại từ các CSV trong ``results/tv3``."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.io import read_csv_rows


def _draw_fit(axis, raw: list[dict], slopes: list[dict], method: str, phase: str, metric: str) -> None:
    """Vẽ trung vị theo N của một phương án và đường hồi quy log–log của nó."""
    rows = [r for r in raw if r["phase"] == phase and r["method"] == method]
    sizes = sorted({int(r["size"]) for r in rows})
    medians = np.array([float(np.median([float(r[metric]) for r in rows if int(r["size"]) == n])) for n in sizes])
    fit = next(r for r in slopes if (r["method"], r["phase"], r["metric"], int(r["minimum"])) == (method, phase, metric, min(sizes)))
    ci = f' [{float(fit["ci_low"]):.2f}; {float(fit["ci_high"]):.2f}]' if fit.get("ci_low") else ""
    line, = axis.loglog(sizes, medians, ".", label=f'{method}: slope {float(fit["slope"]):.2f}{ci}')
    lx = np.log(sizes)
    coef = np.polyfit(lx, np.log(np.maximum(medians, 1e-12)), 1)
    axis.loglog(sizes, np.exp(np.polyval(coef, lx)), "-", color=line.get_color(), linewidth=1)
    axis.set(xlabel="Weights N", ylabel=metric, title=f"{phase} (lines: OLS fit)")


def plot_loglog(folder: Path) -> None:
    """``complexity.png``: thời gian, đỉnh RSS và đỉnh cấp phát theo N, kèm đường tham chiếu độ dốc 1."""
    from matplotlib import pyplot as plt

    raw, slopes = (read_csv_rows(folder / name) for name in ("complexity_loglog.csv", "complexity_slopes.csv"))
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    for index, phase in enumerate(("select", "quantize")):
        for method in sorted({row["method"] for row in raw}):
            for axis, metric in zip(axes[index], ("seconds", "peak_rss_bytes", "peak_traced_bytes")):
                _draw_fit(axis, raw, slopes, method, phase, metric)
        for axis in axes[index]:
            lo, hi = axis.get_ylim()
            n0, n1 = 4096, 4194304
            y0 = np.sqrt(lo * hi) / 30
            axis.loglog([n0, n1], [y0, y0 * n1 / n0], "k:", linewidth=1, label="slope 1 reference")
            axis.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(folder / "complexity.png", dpi=130)
    plt.close(fig)


def plot_ns_per_weight(folder: Path) -> None:
    """``ns_per_weight.png``: nano giây mỗi trọng số theo N; vạch đứng là lúc dữ liệu vượt L2 và L3."""
    from matplotlib import pyplot as plt

    summary = read_csv_rows(folder / "complexity_summary.csv")
    caches = read_csv_rows(folder / "cache_levels.csv") if (folder / "cache_levels.csv").exists() else []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, phase in zip(axes, ("select", "quantize")):
        for method in sorted({r["method"] for r in summary}):
            rows = sorted((r for r in summary if (r["method"], r["phase"]) == (method, phase)), key=lambda r: int(r["size"]))
            line, = axis.semilogx([int(r["size"]) for r in rows], [float(r["ns_per_element"]) for r in rows], "o-", label=method)
            for cache in caches:
                if (cache["method"], cache["phase"]) == (method, phase) and cache["crossing_n"]:
                    axis.axvline(float(cache["crossing_n"]), color=line.get_color(),
                                 linestyle="--" if cache["level"] == "L2" else ":", linewidth=0.8)
        axis.set(xlabel="Weights N (dashed: working set = L2, dotted: = L3)", ylabel="ns per weight", title=phase)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "ns_per_weight.png", dpi=130)
    plt.close(fig)
