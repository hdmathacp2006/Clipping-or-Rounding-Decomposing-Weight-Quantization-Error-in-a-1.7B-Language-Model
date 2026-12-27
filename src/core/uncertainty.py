"""CI bootstrap ghép cặp theo tài liệu, và phép kiểm xem CI đó phủ giá trị đúng bao nhiêu phần trăm."""
from __future__ import annotations

from math import lgamma, log, pi
from statistics import NormalDist
from typing import Any, Iterator

import numpy as np


def ratio_interval(differences: Any, tokens: Any, samples: int, confidence: float,
                   rng: np.random.Generator) -> tuple[float, float, float]:
    """``(giá trị, cận dưới, cận trên)`` của Σdifferences / Σtokens; mỗi lượt bootstrap bốc lại cả tài liệu."""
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
    """``ratio_interval`` với số mẫu và mức tin cậy lấy từ mục ``analysis``."""
    return ratio_interval(differences, tokens, settings["bootstrap_samples"], settings["confidence"], rng)


def coverage(settings: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Độ phủ đo được khi hiệu NLL là số Gauss, theo số tài liệu; kèm khoảng Wilson."""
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
    """Khoảng Wilson của tỉ lệ ``hits / trials``."""
    z = NormalDist().inv_cdf((1.0 + confidence) / 2.0)
    rate = hits / trials
    divisor = 1.0 + z * z / trials
    center = (rate + z * z / (2.0 * trials)) / divisor
    radius = z * float(np.sqrt(rate * (1.0 - rate) / trials + z * z / (4.0 * trials**2))) / divisor
    return center - radius, center + radius


def plasmode_hits(diff: np.ndarray, tok: np.ndarray, documents: int, cluster: int, trials: int, samples: int, confidence: float,
                  rng: np.random.Generator) -> tuple[int, list[float]]:
    """``(số lần CI chứa giá trị đúng, độ rộng của từng CI)`` khi bốc ``documents`` mục từ các tài liệu thật, mỗi tài liệu lặp ``cluster`` lần."""
    truth, hits, widths = float(diff.sum() / tok.sum()), 0, []
    for _ in range(trials):
        picked = np.repeat(rng.integers(0, diff.size, size=-(-documents // cluster)), cluster)[:documents]
        _, low, high = ratio_interval(diff[picked], tok[picked], samples, confidence, rng)
        hits += int(low <= truth <= high)
        widths.append(high - low)
    return hits, widths


def plasmode_coverage(settings: dict[str, Any], differences: Any, tokens: Any) -> Iterator[dict[str, Any]]:
    """Độ phủ khi hiệu NLL lấy từ số thật ``(ΔL_i, n_i)`` của một lượt GPU.

    Coi 62 tài liệu đã đo là tổng thể, nên giá trị đúng là ΣΔL/Σn của chúng. Mỗi lần thử bốc n tài liệu có hoàn lại, dựng CI như
    thường và xem CI có chứa giá trị đúng không. Kịch bản phụ thuộc: chỉ bốc n/m tài liệu khác nhau rồi lặp mỗi tài liệu m lần,
    trong khi CI vẫn coi n mục là độc lập.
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
        hits, widths = plasmode_hits(diff, tok, n, m, trials, samples, confidence, rng)
        low, high = wilson(hits, trials, settings["confidence"])
        yield {"scenario": scenario, "documents": n, "cluster_size": m, "confidence": settings["confidence"],
               "trials": trials, "draws": settings["coverage_bootstrap_samples"], "coverage": hits / trials,
               "wilson_low": low, "wilson_high": high, "median_ci_width": float(np.median(widths)), "truth": truth}


class PairedDocuments:
    """NLL từng tài liệu của nhiều cấu hình trong một lượt chấm, dùng chung một bộ mẫu bootstrap để so ghép cặp.

    ``results``: tên → điểm có ``doc_stats``; phải có ``fp32_reference`` làm mốc.
    """

    def __init__(self, results: dict[str, dict], analysis: dict[str, Any]) -> None:
        """Bốc sẵn chỉ số bootstrap theo ``bootstrap_seed`` và ``bootstrap_samples``."""
        documents = results["fp32_reference"]["doc_stats"]
        self.results = results
        self.tokens = np.array([d["tokens"] for d in documents], dtype=float)
        self.alpha = (1 - analysis["confidence"]) / 2
        self.draws = np.random.default_rng(analysis["bootstrap_seed"]).integers(
            0, self.tokens.size, size=(analysis["bootstrap_samples"], self.tokens.size))

    def nll(self, name: str) -> np.ndarray:
        """NLL của từng tài liệu; báo lỗi nếu số token không khớp với FP32."""
        documents = self.results[name]["doc_stats"]
        if [d["tokens"] for d in documents] != self.tokens.astype(int).tolist():
            raise ValueError(f"{name}: per-document token counts differ from FP32")
        return np.array([d["nll"] for d in documents])

    def gap(self, name: str, reference: str = "fp32_reference") -> tuple[float, np.ndarray]:
        """``(giá trị, mẫu bootstrap)`` của NLL/token của ``name`` trừ của ``reference``."""
        difference = self.nll(name) - self.nll(reference)
        boot = difference[self.draws].sum(axis=1) / self.tokens[self.draws].sum(axis=1)
        return difference.sum() / self.tokens.sum(), boot

    def ci(self, samples: np.ndarray) -> list[float]:
        """Hai đầu khoảng percentile của ``samples``."""
        return [float(v) for v in np.quantile(samples, [self.alpha, 1 - self.alpha])]


def t_quantile(probability: float, freedom: int) -> float:
    """Phân vị của phân phối Student, tính bằng tích phân Simpson và chia đôi (không cần SciPy)."""
    log_scale = lgamma((freedom + 1) / 2) - lgamma(freedom / 2) - 0.5 * log(freedom * pi)

    def cdf(x: float) -> float:
        """P(T <= x) với x >= 0."""
        grid = np.linspace(0.0, x, 2001)
        density = np.exp(log_scale - (freedom + 1) / 2 * np.log1p(grid**2 / freedom))
        return 0.5 + float((density[0] + density[-1] + 4 * density[1:-1:2].sum() + 2 * density[2:-1:2].sum()) * x / 6000)

    low, high = 0.0, 1000.0
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if cdf(middle) < probability else (low, middle)
    return (low + high) / 2


def _counts(picked: np.ndarray, size: int) -> np.ndarray:
    """Mỗi hàng của ``picked`` là một lượt bốc chỉ số; trả số lần mỗi chỉ số được bốc trong lượt đó."""
    offset = picked + size * np.arange(len(picked))[:, None]
    return np.bincount(offset.ravel(), minlength=size * len(picked)).reshape(len(picked), size)


def two_source_interval(difference: np.ndarray, tokens: np.ndarray, grids: np.ndarray, documents: np.ndarray,
                        confidence: float) -> tuple[float, float]:
    """CI percentile của hiệu trung bình qua các lưới khi mỗi lượt bốc lại cả lưới lẫn tài liệu.

    ``difference``: (lưới, tài liệu), tổng ΔNLL. ``grids``, ``documents``: chỉ số đã bốc, mỗi hàng một lượt.
    """
    by_document = _counts(documents, tokens.size)
    boot = ((_counts(grids, len(difference)) @ difference) * by_document).sum(axis=1) / (grids.shape[1] * (by_document @ tokens))
    alpha = (1 - confidence) / 2
    low, high = np.quantile(boot, [alpha, 1 - alpha])
    return float(low), float(high)


def source_errors(difference: np.ndarray, tokens: np.ndarray) -> tuple[float, float, float]:
    """``(hiệu trung bình, sai số chuẩn do lưới, sai số chuẩn do tài liệu)`` của ΔNLL/token; phần tài liệu dùng công thức tỉ số tuyến tính hóa."""
    each = difference.sum(axis=1) / tokens.sum()
    mean, size = float(each.mean()), tokens.size
    rest = difference.mean(axis=0) - mean * tokens
    return mean, float(each.std(ddof=1) / np.sqrt(len(each))), float(np.sqrt((rest**2).sum() * size / (size - 1)) / tokens.sum())


def two_source_coverage(difference: np.ndarray, tokens: np.ndarray, settings: dict[str, Any],
                        rng: np.random.Generator) -> tuple[int, int]:
    """Số lần hai loại CI chứa giá trị đúng: CI bốc lại cả hai nguồn, và CI Student cộng hai phương sai.

    Mỗi lần thử sinh một bộ lưới mới: hiệu ứng lưới là số Gauss có độ lệch chuẩn đo được, tài liệu và phần dư lưới × tài liệu bốc lại
    từ số thật.
    """
    count, size = difference.shape
    mean, grid_error, _ = source_errors(difference, tokens)
    each = difference.sum(axis=1) / tokens.sum()
    effect = difference.mean(axis=0) - mean * tokens
    rest = difference - each[:, None] * tokens - effect
    student = t_quantile((1 + settings["confidence"]) / 2, count - 1)
    samples, hits, wide_hits = settings["coverage_bootstrap_samples"], 0, 0
    for _ in range(settings["coverage_trials"]):
        picked = rng.integers(size, size=size)
        shift = mean + rng.normal(0, grid_error * np.sqrt(count), count)
        drawn, weight = shift[:, None] * tokens[picked] + effect[picked] + rest[rng.integers(count, size=count)][:, picked], tokens[picked]
        low, high = two_source_interval(drawn, weight, rng.integers(count, size=(samples, count)), rng.integers(size, size=(samples, size)),
                                        settings["confidence"])
        hits += int(low <= mean <= high)
        centre, one, two = source_errors(drawn, weight)
        wide_hits += int(abs(centre - mean) <= student * np.hypot(one, two))
    return hits, wide_hits


def order_dependence(differences: Any, tokens: Any, blocks: list[int], permutations: int, settings: dict[str, Any],
                     rng: np.random.Generator) -> tuple[float, float, dict[int, tuple[float, float, float]]]:
    """Các tài liệu đứng cạnh nhau có phụ thuộc nhau không?

    Trả tương quan bậc một của phần dư ``D_i − δ·n_i`` theo thứ tự tài liệu, p-value hoán vị hai phía, và với mỗi độ dài khối:
    ``(cận dưới, cận trên, độ rộng chia cho CI thường)`` của block bootstrap vòng.
    """
    diff, tok = np.asarray(differences, dtype=float), np.asarray(tokens, dtype=float)
    rest = diff - diff.sum() / tok.sum() * tok
    rest = rest - rest.mean()
    lag = lambda x: float((x[:-1] * x[1:]).sum() / (x**2).sum())
    seen, null = lag(rest), np.array([lag(rng.permutation(rest)) for _ in range(permutations)])
    p_value = float((1 + (np.abs(null - null.mean()) >= abs(seen - null.mean())).sum()) / (1 + permutations))
    alpha, samples, size = (1 - settings["confidence"]) / 2, settings["bootstrap_samples"], tok.size
    _, low, high = interval(diff, tok, settings, rng)
    found = {}
    for length in blocks:
        start = rng.integers(size, size=(samples, -(-size // length)))
        picked = ((start[..., None] + np.arange(length)) % size).reshape(samples, -1)[:, :size]
        ends = np.quantile(diff[picked].sum(axis=1) / tok[picked].sum(axis=1), [alpha, 1 - alpha])
        found[length] = (float(ends[0]), float(ends[1]), float((ends[1] - ends[0]) / (high - low)))
    return seen, p_value, found
