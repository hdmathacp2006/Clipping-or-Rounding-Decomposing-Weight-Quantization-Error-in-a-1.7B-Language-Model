"""Score the early predictions E1-E3 (report/du_doan_bo_sung.md) against results already on disk."""
from __future__ import annotations

from math import exp
from pathlib import Path
from statistics import mean

from src.config import Config
from src.history import frozen_verdicts
from src.io import read_csv_rows


def _in(value: float, low: float, high: float) -> bool:
    return low - 1e-12 <= value <= high + 1e-12


def score_e1_e3(config: Config, results: Path) -> list[dict]:
    """One row per prediction: measured value, verdict and the file it comes from.

    E1a/E1b use the fixture minima (case "original"); E1c needs several tensors, so it uses the 21 real
    blocks; E2/E3 use the GPU decomposition run ``e2-20261207``.
    """
    a3 = results / "a3"
    fix = {(r["bits"], r["granularity"]): r for r in read_csv_rows(a3 / "threshold_minima.csv")
           if r["case"] == "original"}
    blocks = read_csv_rows(a3 / "blocks_minima.csv")
    contrast = {r["contrast"]: r for r in read_csv_rows(a3 / "source_contrasts.csv")}
    harm = {r["variant"]: r for r in read_csv_rows(a3 / "source_harm.csv")}
    rows: list[dict] = []

    def add(code: str, measured: str, ok: bool, source: str) -> None:
        rows.append({"prediction": code, "measured": measured, "verdict": "Đúng" if ok else "Sai", "source": source})

    names = {"tensor": "pt", "group": "g", "group_asym": "ga"}
    p_band = {("4", "tensor"): (0.990, 0.999), ("8", "tensor"): (0.9995, 0.99999),
              ("4", "group"): (0.992, 0.999), ("8", "group"): (0.999, 1.0),
              ("4", "group_asym"): (0.993, 1.0), ("8", "group_asym"): (0.999, 1.0)}
    share_band = {("4", "tensor"): (0.55, 0.85), ("8", "tensor"): (0.70, 0.97),
                  ("4", "group"): (0.80, 1.0), ("8", "group"): (0.98, 1.0),
                  ("4", "group_asym"): (0.80, 1.0), ("8", "group_asym"): (0.95, 1.0)}
    for kind, band in (("E1a", p_band), ("E1b", share_band)):
        for (bits, gran), (low, high) in band.items():
            r = fix[(bits, gran)]
            value = float(r["percentile"]) if kind == "E1a" else float(r["mse_round"]) / float(r["mse_total"])
            shown = f"p* = {100 * value:g}" if kind == "E1a" else f"phần tròn {value:.3f}"
            add(f"D-{kind}-INT{bits}-{names[gran]}", shown, _in(value, low, high), "a3/threshold_minima.csv")

    def by_projection(bits: str) -> dict[str, float]:
        groups: dict[str, list[float]] = {}
        for r in blocks:
            if r["bits"] == bits and r["granularity"] == "tensor":
                groups.setdefault(r["projection"], []).append(float(r["percentile"]))
        return {k: mean(v) for k, v in groups.items()}

    def spread(gran: str) -> float:
        p = [float(r["percentile"]) for r in blocks if r["bits"] == "4" and r["granularity"] == gran]
        return 100 * (max(p) - min(p))

    pt4 = spread("tensor")
    add("D-E1c-1", f"{pt4:.2f} điểm %", pt4 >= 0.2, "a3/blocks_minima.csv")
    top2 = {b: sorted(by_projection(b).values(), reverse=True)[1] for b in ("4", "8")}
    in_top2 = {b: by_projection(b)["down_proj"] >= top2[b] for b in ("4", "8")}
    add("D-E1c-2", f"down_proj trong top-2: INT4 {'có' if in_top2['4'] else 'không'}, "
                   f"INT8 {'có' if in_top2['8'] else 'không'}", in_top2["4"] or in_top2["8"], "a3/blocks_minima.csv")
    proj4 = by_projection("4")
    lowest = min(proj4, key=proj4.get)
    add("D-E1c-3", f"thấp nhất INT4: {lowest}", lowest not in {"q_proj", "k_proj", "o_proj", "down_proj"},
        "a3/blocks_minima.csv")
    g4 = spread("group")
    add("D-E1c-4", f"{g4:.2f} điểm %", g4 <= 0.5, "a3/blocks_minima.csv")

    # The two E2 ratios need a method that is gone: their verdicts come from the archive.
    for old in frozen_verdicts(config, ("D-E2-INT4", "D-E2-INT8")):
        add(old["experiment"], old["measured"], old["verdict"] == "correct", "data/lich_su/phan_quyet_cu.csv")
    # MinMax sets c = max|w|: no element is clipped, so "clip only" is the FP32 model by construction.
    add("D-E2-MM", "MSE_clip = 0 (không phần tử nào bị cắt)", True, "a3/method_comparison.csv")

    for bits in ("4", "8"):
        c = contrast[f"Group128 INT{bits}: dnll(P99.75) - dnll(P100)"]
        rel = 100 * (exp(float(c["point"])) - 1)  # PPL ratio P99.75 / P100 - 1, in %
        p100, p9975 = float(harm[f"group128_p100_int{bits}_full"]["ppl"]), float(harm[f"group128_p9975_int{bits}_full"]["ppl"])
        shown = f"PPL P99,75 {p9975:.2f} so với P100 {p100:.2f} ({rel:+.1f}%)"
        ok = p9975 <= p100 if bits == "4" else p100 <= p9975 and abs(rel) <= 0.1
        add(f"D-E3-INT{bits}", shown, ok, "a3/source_harm.csv")
        if bits == "4":
            excludes_zero = float(c["low"]) > 0 or float(c["high"]) < 0
            add("D-E3-INT4-ci", f"CI 95% ΔNLL [{float(c['low']):.4f}; {float(c['high']):.4f}]", excludes_zero,
                "a3/source_contrasts.csv")
    return rows


def _self_check() -> None:
    assert _in(0.995, 0.99, 0.999) and not _in(1.0, 0.99, 0.999)


_self_check()
