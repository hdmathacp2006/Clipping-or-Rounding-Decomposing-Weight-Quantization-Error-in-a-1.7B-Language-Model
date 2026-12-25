"""Nhóm lệch tâm bao nhiêu thì zero-point của Group128Asym đáng 8 bit thêm vào?

Đầu vào: ``data/blocks``. Đầu ra: ``results/a3/switch_sweep.csv``, ``switch_summary.csv``.
Phụ trách: TV2.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only switch_point``
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy
from src.core.io import save_tables
from src.experiments.block_data import load_blocks


def predicted_asym_ratio(off_centre, bits: int):
    """MSE bất đối xứng / đối xứng của một nhóm, dự đoán từ độ lệch tâm d chỉ bằng bước lượng tử.

    Bước đối xứng là ``max|w| / Q`` với ``Q = 2^(b-1) - 1``, bước bất đối xứng là ``(hi - lo) / (2^b - 1)``. Với ``d = |hi + lo| / (hi - lo)`` thì
    ``hi - lo = 2 max|w| / (1 + d)``, và MSE tỉ lệ với bình phương của bước.
    """
    return (2 * ((1 << (bits - 1)) - 1) / ((1 << bits) - 1) / (1 + off_centre)) ** 2


def bit_penalty(group: int) -> float:
    """Hệ số MSE mà ``8/G`` bit thêm (zero-point uint8) mua được, tính theo 6,02 dB mỗi bit."""
    return 2.0 ** (-2 * 8 / group)


def switch_point(bits: int, group: int) -> float:
    """Độ lệch tâm mà tại đó Asym vừa đủ bù zero-point (0 nếu lúc nào cũng bù)."""
    return max(0.0, float(np.sqrt(predicted_asym_ratio(0.0, bits) / bit_penalty(group)) - 1))


def switch_sweep(config: Config, blocks) -> list[dict]:
    """Thí nghiệm nghịch: ép độ lệch tâm của nhóm thật về d, giữ nguyên mọi thứ khác.

    Trong mỗi nhóm, phía chứa |w| lớn nhất không đổi, phía kia được co giãn để cực trị của nó bằng ``(1 - d) / (1 + d)`` lần đỉnh.
    """
    group, study = config["quantization"]["group_size"], config["a3"]["switch_sweep"]
    rows = []
    for d in study["off_centre"]:
        for meta, values in blocks:
            w = values[: study["groups"] * group].reshape(-1, group)
            w = np.where((w.max(axis=1) >= -w.min(axis=1))[:, None], w, -w)  # đưa |w| lớn nhất về phía dương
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
    """Trung vị và số khối mà Asym đáng thêm bit, theo d và số bit."""
    group = config["quantization"]["group_size"]
    out = []
    for bits, d in dict.fromkeys((r["bits"], r["off_centre"]) for r in rows):
        ratio = np.array([r["asym_over_sym"] for r in rows if (r["bits"], r["off_centre"]) == (bits, d)])
        out.append(dict(bits=bits, off_centre=d, blocks=ratio.size, median_ratio=float(np.median(ratio)),
                        min_ratio=float(ratio.min()), max_ratio=float(ratio.max()), predicted=predicted_asym_ratio(d, bits),
                        bit_penalty=bit_penalty(group), switch_point=switch_point(bits, group),
                        blocks_paying_back=int((ratio < bit_penalty(group)).sum())))
    return out


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``results/a3/switch_sweep.csv`` và ``switch_summary.csv``."""
    rows = switch_sweep(config, load_blocks(config))
    save_tables(config.path("results") / "a3", {"switch_sweep": rows, "switch_summary": switch_summary(config, rows)})
    return {}
