"""CI 95% bootstrap theo tài liệu phủ giá trị đúng bao nhiêu phần trăm?

Đầu vào: NLL từng tài liệu của một lượt GPU đã lưu (``analysis.coverage_snapshot``) và số Gauss có seed.
Đầu ra: ``results/tv3/coverage.csv``, ``coverage.png``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only coverage``
"""
from __future__ import annotations

from pathlib import Path

from src.core.config import Config
from src.core.io import aligned, read_csv_rows, read_json, save_table, verify_inventory
from src.core.uncertainty import coverage, plasmode_coverage


def coverage_rows(config: Config) -> list[dict]:
    """Độ phủ với số Gauss, rồi với hiệu NLL thật của từng tài liệu."""
    analysis = config["analysis"]
    folder = config.path("snapshots") / analysis["coverage_snapshot"]
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    evaluation = read_json(folder / "matrix.json")["evaluation"]
    first, second = (evaluation[name]["doc_stats"] for name in analysis["coverage_pair"])
    differences = [b["nll"] - a["nll"] for a, b in zip(first, second, strict=True)]
    tokens = [a["tokens"] for a in first]
    return [*coverage(analysis), *plasmode_coverage(analysis, differences, tokens)]


def plot_coverage(folder: Path) -> None:
    """``coverage.png``: độ phủ đo được theo số tài liệu, thanh là khoảng Wilson 95%."""
    from matplotlib import pyplot as plt

    table = read_csv_rows(folder / "coverage.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for scenario, marker in (("gaussian", "s"), ("independent", "o"), ("clustered", "x")):
        rows = [r for r in table if r["scenario"] == scenario]
        if not rows:
            continue
        xs = [int(r["documents"]) + (0.6 * int(r["cluster_size"]) if scenario == "clustered" else 0) for r in rows]
        rates = [float(r["coverage"]) for r in rows]
        err = [[rate - float(r["wilson_low"]) for rate, r in zip(rates, rows)],
               [float(r["wilson_high"]) - rate for rate, r in zip(rates, rows)]]
        label = {"gaussian": "Gaussian i.i.d. documents", "independent": "plasmode: real 62 documents",
                 "clustered": "plasmode, clusters m = " + ", ".join(r["cluster_size"] for r in rows)}[scenario]
        ax.errorbar(xs, rates, yerr=err, fmt=marker, capsize=3, label=label)
    ax.axhline(float(table[0]["confidence"]), linestyle=":", color="black")
    ax.set(xlabel="Documents n", ylabel="Empirical coverage (Wilson 95%)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(folder / "coverage.png", dpi=130)
    plt.close(fig)


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/tv3/coverage.csv`` và hình ``coverage.png``."""
    folder = config.path("results") / "tv3"
    save_table(folder / "coverage.csv", aligned(coverage_rows(config)))
    plot_coverage(folder)
    return {}
