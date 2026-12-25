"""Sai số cắt có làm đầu ra ``W·x`` co về 0 một cách có hệ thống không, và hai nguồn sai số có cộng dồn không?

Đầu vào: ``data/blocks`` và đầu vào thử x ~ N(0, I). Đầu ra: ``results/a3/signal_correlation.csv`` và bản tóm tắt.
Phụ trách: TV2.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only signal``
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.quant.quantize import quantize_groupwise_numpy
from src.core.io import save_tables
from src.experiments.block_data import load_blocks


def signal_correlation(config: Config, blocks):
    """Tương quan giữa sai số đầu ra của từng nguồn và tín hiệu, cho mỗi khối và phân vị.

    Đặt ``y = W·x``, ``y_c = E_c·x``, ``y_r = E_r·x``. ``corr(y_c, y) > 0`` nghĩa là cắt làm đầu ra co về 0; sai số độc lập với tín hiệu cho
    tương quan gần 0. ``R = Σ(y_c + y_r)² / (Σy_c² + Σy_r²)`` bằng 1 khi hai nguồn cộng dồn.
    """
    settings = config["a3"]["signal_probes"]
    group = config["quantization"]["group_size"]
    rng = np.random.default_rng(settings["seed"])
    for meta, values in blocks:
        rows = meta["rows"]
        weights = values.reshape(rows, -1)
        probes = rng.standard_normal((weights.shape[1], settings["count"]))
        signal = weights @ probes
        for bits in config["quantization"]["bits"]:
            variants = {
                "group128_p9975": sources_group(values, bits, group, settings["group_percentile"]),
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
    """Hệ số tương quan Pearson của hai mảng."""
    a, b = a.ravel(), b.ravel()
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def sources_group(values, bits, group, percentile):
    """Ma trận sai số cắt và sai số làm tròn của Group128 ở một phân vị."""
    result, scales = quantize_groupwise_numpy(values, bits, group, percentile=percentile)
    bound = np.repeat(scales * ((1 << (bits - 1)) - 1), group)[: values.size]
    clipped = np.clip(values, -bound, bound)
    return values - clipped, clipped - result.restored, np.abs(values) > bound


def signal_summary(rows):
    """Trung vị trên các khối của từng số bit và phân vị."""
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


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/a3/signal_correlation.csv`` và bản tóm tắt."""
    rows = list(signal_correlation(config, load_blocks(config)))
    save_tables(config.path("results") / "a3", {"signal_correlation": rows, "signal_correlation_summary": list(signal_summary(rows))})
    return {}
