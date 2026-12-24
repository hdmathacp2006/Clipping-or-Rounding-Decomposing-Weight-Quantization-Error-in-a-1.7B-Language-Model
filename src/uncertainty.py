"""Paired bootstrap intervals and simulated coverage checks."""
from __future__ import annotations

from statistics import NormalDist
from typing import Any, Iterator

import numpy as np


def ratio_interval(differences: Any, tokens: Any, samples: int, confidence: float,
                   rng: np.random.Generator) -> tuple[float, float, float]:
    """``(point, low, high)`` of sum(differences)/sum(tokens), percentile bootstrap over paired documents."""
    diff_arr = np.asarray(differences, dtype=np.float64)
    tok_arr = np.asarray(tokens, dtype=np.float64)
    if len(tok_arr) < 2 or diff_arr.shape != tok_arr.shape or np.any(tok_arr <= 0):
        raise ValueError("Need at least two paired documents with positive token counts")
    if not np.isfinite(diff_arr).all():
        raise ValueError("Non-finite document NLL")
    sample = rng.integers(len(tok_arr), size=(int(samples), len(tok_arr)))
    draws = diff_arr[sample].sum(axis=1) / tok_arr[sample].sum(axis=1)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha])
    return float(diff_arr.sum() / tok_arr.sum()), float(low), float(high)


def interval(differences: Any, tokens: Any, settings: dict[str, Any],
             rng: np.random.Generator) -> tuple[float, float, float]:
    """``ratio_interval`` with the sample count and confidence of the ``analysis`` section."""
    return ratio_interval(differences, tokens, settings["bootstrap_samples"], settings["confidence"], rng)


def coverage(settings: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Measure empirical Wilson coverage of the paired bootstrap across document counts."""
    rng = np.random.default_rng(settings["bootstrap_seed"])
    trials = settings["coverage_trials"]
    truth = settings["coverage_delta_nll"]
    for n in settings["coverage_sizes"]:
        hits = 0
        for _ in range(trials):
            tokens = rng.integers(1, settings["token_block_size"] + 1, size=n)
            differences = tokens * (truth + rng.normal(0, settings["coverage_paired_halfwidth"], n))
            _, low, high = interval(differences, tokens, settings, rng)
            hits += int(low <= truth <= high)
        low, high = wilson(hits, trials, settings["confidence"])
        yield {
            "scenario": "gaussian",
            "documents": n,
            "cluster_size": 1,
            "confidence": settings["confidence"],
            "trials": trials,
            "draws": settings["bootstrap_samples"],
            "coverage": hits / trials,
            "wilson_low": low,
            "wilson_high": high,
        }


def wilson(hits: int, trials: int, confidence: float) -> tuple[float, float]:
    """Wilson score interval of a hit rate."""
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    rate = hits / trials
    divisor = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / divisor
    radius = z * float(np.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials**2))) / divisor
    return center - radius, center + radius


def plasmode_coverage(settings: dict[str, Any], differences: Any, tokens: Any) -> Iterator[dict[str, Any]]:
    """Coverage of the paired document bootstrap on the real per-document (ΔL_i, n_i) of one GPU run.

    The 62 measured documents are the population, so the truth is ΣΔL/Σn over them. A trial draws n
    documents with replacement, builds the usual CI and checks whether it contains the truth.
    Dependence scenario: only n/m distinct documents are drawn and each appears m times (perfectly
    correlated clusters), while the CI still treats the n entries as independent.
    """
    diff = np.asarray(differences, dtype=np.float64)
    tok = np.asarray(tokens, dtype=np.float64)
    truth = float(diff.sum() / tok.sum())
    rng = np.random.default_rng(settings["bootstrap_seed"])
    trials = settings["coverage_trials"]
    samples, confidence = settings["coverage_bootstrap_samples"], settings["confidence"]
    scenarios = [("independent", n, 1) for n in settings["coverage_sizes"]]
    scenarios += [("clustered", max(settings["coverage_sizes"]), m) for m in settings["coverage_cluster_sizes"]]
    for scenario, n, m in scenarios:
        hits, widths = 0, []
        for _ in range(trials):
            picked = np.repeat(rng.integers(0, diff.size, size=-(-n // m)), m)[:n]
            _, low, high = ratio_interval(diff[picked], tok[picked], samples, confidence, rng)
            hits += int(low <= truth <= high)
            widths.append(high - low)
        low, high = wilson(hits, trials, settings["confidence"])
        yield {"scenario": scenario, "documents": n, "cluster_size": m, "confidence": settings["confidence"],
               "trials": trials, "draws": settings["coverage_bootstrap_samples"], "coverage": hits / trials,
               "wilson_low": low, "wilson_high": high, "median_ci_width": float(np.median(widths)), "truth": truth}
