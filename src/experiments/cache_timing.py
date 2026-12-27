"""Cache nguội làm lượng tử chậm đi bao nhiêu (E11), và số token làm phần giải lượng tử giảm thế nào (E12)?

Hai phép đo mất khoảng 2 phút và E11 đổi kết luận giữa các lượt, nên chúng nằm trong ``scripts/save_timing_run.py``. ``run_all.py`` chỉ
phát lại các lượt đã lưu (có SHA-256), như mục 5.2 của đề cho phép.
Đầu vào: ``data/saved_runs/timing``.
Đầu ra: ``results/tv3/report_run/``, ``results/tv3/large/``, ``results/tv3/server/``, ``results/tv3/repeats/``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only timing``
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter

import numpy as np

from src.core.config import Config
from src.core.io import read_csv_rows
from src.core.scoring import verdict
from src.experiments.timing_replay import TIMING_REPORT, replay_controls, replay_repeats, replay_server, replay_timing
from src.experiments.timing_models import run_timing_models
from src.quant.quantize import quantize_groupwise_numpy


# ---- Phép đo thời gian: kết quả đổi theo từng lượt chạy ----
def _cache_process(job):
    """Một tiến trình riêng của E11: các cặp đo cache nóng và cache nguội khi lượng tử Group128 INT4."""
    process, sizes, pairs, seed, flush_bytes, base_seed, bits, group = job
    flush = np.ones(flush_bytes // 8)
    order_rng = np.random.default_rng([seed, process])
    rows = []
    for size in sizes:
        values = np.random.default_rng(base_seed).normal(size=size)
        quantize_groupwise_numpy(values, bits, group)
        for pair in range(pairs):
            for kind in order_rng.permutation(["warm", "cold"]):
                if kind == "warm":
                    quantize_groupwise_numpy(values, bits, group)  # cùng phép tính, không bấm giờ
                else:
                    flush.sum()  # đọc 4 lần cỡ L3, không bấm giờ
                start = perf_counter()
                quantize_groupwise_numpy(values, bits, group)
                rows.append(dict(process=process, size=size, pair=pair, kind=str(kind), seconds=perf_counter() - start))
    return rows


def _matmul_process(job):
    """E12 trong một tiến trình đã cố định số luồng BLAS trước khi nạp NumPy."""
    (out_features, in_features), token_counts, group, seed, base_seed, repeats, weight_std = job
    import numpy as np  # noqa: F811 - loaded after the thread variables were set
    from src.quant.ops_numpy import NUMPY_OPS

    rng = np.random.default_rng(base_seed)
    weight = (rng.standard_normal(out_features * in_features) * weight_std).astype(np.float32).reshape(-1, group)
    scales = (np.abs(weight).max(axis=1) / 7).astype(np.float32)
    codes = np.clip(np.rint(weight / scales[:, None]), -7, 7).astype(np.int8)
    packed = NUMPY_OPS.pack_int4(codes)
    x_all = np.random.default_rng(seed).standard_normal((in_features, max(token_counts))).astype(np.float32)
    reference_w = (codes.astype(np.float64) * scales.astype(np.float64)[:, None]).reshape(out_features, in_features)
    rows = []
    for tokens in token_counts:
        x = x_all[:, :tokens]
        decode, multiply = [], []
        for _ in range(repeats + 1):  # lượt đầu là làm nóng
            start = perf_counter()
            w = (NUMPY_OPS.unpack_int4(packed, (codes.size,)).reshape(-1, group).astype(np.float32)
                 * scales[:, None]).reshape(out_features, in_features)
            middle = perf_counter()
            y = w @ x
            end = perf_counter()
            decode.append(middle - start), multiply.append(end - middle)
        reference = reference_w @ x.astype(np.float64)
        d, m = float(np.median(decode[1:])), float(np.median(multiply[1:]))
        rows.append(dict(tokens=tokens, decode_seconds=d, matmul_seconds=m, decode_share=d / (d + m),
                         relative_error=float(np.linalg.norm(y - reference) / np.linalg.norm(reference))))
    return rows


def _timing_round(config: Config) -> dict:
    """Một vòng đo độc lập của E11 và E12."""
    from src.experiments.complexity import cache_sizes

    s, c = config["holdout"], config["holdout"]["criteria"]
    e11 = s["e11"]
    l3 = cache_sizes().get("L3", config["analysis"]["l3_fallback_bytes"])
    raw = []
    for process in range(e11["processes"]):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            raw += pool.submit(_cache_process, (process, e11["sizes"], e11["pairs"], e11["seed"],
                                                e11["flush_multiple"] * l3, config["seed"], e11["bits"],
                                                config["quantization"]["group_size"])).result()
    cache = []
    for process in range(e11["processes"]):
        for size in e11["sizes"]:
            med = {k: float(np.median([r["seconds"] for r in raw if (r["process"], r["size"], r["kind"]) == (process, size, k)]))
                   for k in ("warm", "cold")}
            cache.append(dict(process=process, size=size, l3_bytes=l3, median_warm=med["warm"], median_cold=med["cold"],
                              cold_over_warm=med["cold"] / med["warm"]))
    ratio = {size: float(np.median([r["cold_over_warm"] for r in cache if r["size"] == size])) for size in e11["sizes"]}
    small, large = e11["sizes"]
    gap = ratio[small] - ratio[large]

    e12 = s["e12"]
    threads = str(e12["blas_threads"])
    saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({k: threads for k in saved})
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            matmul = pool.submit(_matmul_process, (tuple(e12["shape"]), e12["tokens"], config["quantization"]["group_size"],
                                                   e12["seed"], config["seed"], e12["repeats"], e12["weight_std"])).result()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    share = {r["tokens"]: r["decode_share"] for r in matmul}
    t1, t128 = e12["tokens"]
    return dict(raw=raw, cache=cache, matmul=matmul, gap=gap, share=share,
                e11=verdict(gap >= c["e11_gap"]),
                e12=verdict(share[t1] >= c["e12"]["t1_share"] and share[t1] - share[t128] >= c["e12"]["drop"]))


def run_timing(config: Config) -> dict[str, list[dict]]:
    """E11 và E12 lặp qua nhiều vòng; phán quyết chỉ có giá trị khi mọi vòng cùng kết quả, nếu không là ``unstable``."""
    s, c = config["holdout"], config["holdout"]["criteria"]
    rounds = [_timing_round(config) for _ in range(s["timing_rounds"])]
    tagged = lambda key: [dict(round=k, **r) for k, part in enumerate(rounds) for r in part[key]]
    agreed = lambda key: rounds[0][key] if len({part[key] for part in rounds}) == 1 else "unstable"
    small, large = s["e11"]["sizes"]
    t1, t128 = s["e12"]["tokens"]
    listed = lambda values: ", ".join(f"{v:.3f}" for v in values)
    verdicts = [
        dict(experiment="E11", owner="ThanhVien3, ThanhVien1",
             prediction=f"Tỉ số lạnh/ấm ở N = {small} lớn hơn ở N = {large} ít nhất {c['e11_gap']}",
             measured=f"hiệu lạnh/ấm theo vòng: {listed(p['gap'] for p in rounds)} ({len(rounds)} vòng, "
                      f"mỗi vòng trung vị {s['e11']['processes']} tiến trình)",
             verdict=agreed("e11")),
        dict(experiment="E12", owner="ThanhVien4, ThanhVien3",
             prediction=f"Phần giải lượng tử ≥ {c['e12']['t1_share']} ở T = {t1}, giảm ≥ {c['e12']['drop']} ở T = {t128}",
             measured=f"phần giải lượng tử theo vòng: T = {t1}: {listed(p['share'][t1] for p in rounds)}; "
                      f"T = {t128}: {listed(p['share'][t128] for p in rounds)}; {s['e12']['blas_threads']} luồng BLAS",
             verdict=agreed("e12")),
    ]
    return {"e11_cache_raw": tagged("raw"), "e11_cache": tagged("cache"), "e12_decode_share": tagged("matmul"),
            "timing_verdicts": verdicts}


def run(config: Config) -> dict[str, list[dict]]:
    """Phát lại các lượt đo thời gian đã lưu mà báo cáo trích số; trả các vòng E12 cho ``ket_qua.csv``."""
    results = config.path("results")
    replay_timing(config, results)
    replay_controls(config, results)
    replay_server(config, results)
    replay_repeats(config, results)
    run_timing_models(config, results)
    return {"decode_share": [{k: float(v) if k not in ("round", "tokens") else int(v) for k, v in r.items()}
                             for r in read_csv_rows(results / TIMING_REPORT / "e12_decode_share.csv")]}
