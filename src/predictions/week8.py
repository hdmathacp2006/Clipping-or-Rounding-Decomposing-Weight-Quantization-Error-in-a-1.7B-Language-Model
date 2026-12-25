"""Chấm bảy dự đoán nộp ở tuần 8 (``report/du_doan.md``, commit e2e68de, 07/12/2026), commit trước khi đo.

Ba dự đoán về luật chọn ngưỡng có trọng số cắt λ, bốn dự đoán về các phương án khi có ngoại lai và khi lưới lệch. Phần CPU tính lại từ
mẫu ``k_proj``; cặp mô hình λ = 1 và λ = 5 phát lại từ bản lưu ``lambda_pair/tv3-20261206-160353``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.config import Config
from src.core.history import frozen_verdicts
from src.core.io import read_csv_rows, read_json, verify_inventory
from src.quant.ops_numpy import NumpyOps
from src.quant.quantize import qmax_for_bits, quantize_tensor


def histogram_threshold(values: np.ndarray, bits: int, bins: int, weight: float) -> float:
    """Biên ô làm nhỏ nhất ``weight·SSE_clip + N_trong·bước²/12`` trên histogram |w| có ``bins`` ô."""
    counts, edges = NumpyOps().abs_histogram(values, bins=bins)
    candidates, centers = edges[1:], (edges[:-1] + edges[1:]) / 2
    moments = np.stack((counts, counts * centers, counts * centers**2))
    suffix = np.cumsum(moments[:, ::-1], axis=1)[:, ::-1]
    tail_n, tail_sum, tail_sq = np.pad(suffix[:, 1:], ((0, 0), (0, 1)))
    clip = np.maximum(tail_sq - 2 * candidates * tail_sum + candidates**2 * tail_n, 0.0)
    round_ = (counts.sum() - tail_n) * (candidates / qmax_for_bits(bits)) ** 2 / 12
    return float(candidates[np.argmin(weight * clip + round_)])


def lambda_sweep(config: Config, values: np.ndarray) -> list[dict]:
    """Ngưỡng và MSE ứng với từng λ và số bit."""
    settings = config["a3"]["week8"]
    stressed = values.copy()
    stressed[np.argmax(np.abs(values))] *= settings["outlier_multiplier"]
    rows = []
    for case, tensor in (("original", values), ("outlier", stressed)):
        for bits in config["quantization"]["bits"]:
            for weight in settings["lambdas"]:
                r = quantize_tensor(tensor, bits, histogram_threshold(tensor, bits, settings["bins"], weight))
                rows.append(dict(case=case, bits=bits, clip_weight=weight, threshold=r.threshold, step=r.scale,
                                 mse_clip=r.breakdown.mse_clip, mse_round=r.breakdown.mse_round,
                                 mse_total=r.breakdown.mse_total))
    return rows


def lambda_pair(config: Config) -> dict:
    """NLL mỗi token của λ = 5 trừ λ = 1 trên cùng tài liệu, kèm CI bootstrap ghép cặp."""
    folder = config.path("snapshots") / config["a3"]["week8"]["lambda_snapshot"]
    verify_inventory(folder, read_json(folder / "full-manifest.json")["files"])
    first, second = (read_json(folder / f"full-lambda{w}.json")["evaluation"]["clip_weighted_hist_int4"] for w in (1, 5))
    docs = [{d["doc_index"]: d for d in run["doc_stats"]} for run in (first, second)]
    if docs[0].keys() != docs[1].keys() or any(docs[0][i]["tokens"] != docs[1][i]["tokens"] for i in docs[0]):
        raise ValueError("lambda 1 and lambda 5 were not scored on the same documents")
    diff = np.array([docs[1][i]["nll"] - docs[0][i]["nll"] for i in sorted(docs[0])])
    tokens = np.array([docs[0][i]["tokens"] for i in sorted(docs[0])], dtype=float)
    a = config["analysis"]
    draws = np.random.default_rng(a["bootstrap_seed"]).integers(diff.size, size=(a["bootstrap_samples"], diff.size))
    low, high = np.quantile(diff[draws].sum(axis=1) / tokens[draws].sum(axis=1),
                            [(1 - a["confidence"]) / 2, (1 + a["confidence"]) / 2])
    return dict(point=float(diff.sum() / tokens.sum()), low=float(low), high=float(high),
                ppl_lambda1=first["ppl"], ppl_lambda5=second["ppl"])


def score_week8(config: Config, values: np.ndarray, results: Path) -> tuple[list[dict], list[dict]]:
    """``(các phán quyết, bảng quét λ)``; số nào cũng ghi tệp nguồn."""
    sweep = lambda_sweep(config, values)
    cell = {(r["case"], r["bits"], r["clip_weight"]): r for r in sweep}
    lambdas = config["a3"]["week8"]["lambdas"]
    rows: list[dict] = []

    def add(code: str, owner: str, text: str, measured: str, ok: bool, source: str) -> None:
        """Thêm một dòng phán quyết."""
        rows.append(dict(prediction=code, owner=owner, statement=text, measured=measured,
                         verdict="Đúng" if ok else "Sai", source=source))

    monotone = 0
    cases = [(case, bits) for case in ("original", "outlier") for bits in config["quantization"]["bits"]]
    for case, bits in cases:
        series = [cell[(case, bits, w)] for w in lambdas]
        monotone += all(b["threshold"] >= a["threshold"] and b["mse_clip"] <= a["mse_clip"]
                        for a, b in zip(series, series[1:]))
    add("λ-1", "TV3", "Tăng λ: ngưỡng không giảm, MSE cắt không tăng",
        f"đúng ở {monotone}/{len(cases)} ca (gốc, ngoại lai × INT4, INT8)", monotone == len(cases), "a3/week8_lambda.csv")
    one, five, hit = cell[("original", 4, 1)], cell[("original", 4, 5)], cell[("outlier", 4, 5)]
    add("λ-2", "TV3", "INT4: λ = 5 giảm MSE cắt nhưng tăng MSE tổng so với λ = 1; ngoại lai ×10 làm bước ở λ = 5 tăng",
        f"MSE cắt {one['mse_clip']:.3g} → {five['mse_clip']:.3g}, tổng {one['mse_total']:.3g} → {five['mse_total']:.3g}; "
        f"bước {five['step']:.4f} → {hit['step']:.4f}",
        five["mse_clip"] < one["mse_clip"] and five["mse_total"] > one["mse_total"] and hit["step"] > five["step"],
        "a3/week8_lambda.csv")
    pair = lambda_pair(config)
    add("λ-3", "TV3", "Mô hình INT4: NLL/token của λ = 5 thấp hơn λ = 1",
        f"NLL5 − NLL1 = {pair['point']:.4f} [{pair['low']:.4f}; {pair['high']:.4f}], "
        f"PPL {pair['ppl_lambda1']:.1f} → {pair['ppl_lambda5']:.1f}", pair["high"] < 0,
        config["a3"]["week8"]["lambda_snapshot"])

    density = {(r["severity"], float(r["p_times_group"]), r["method"]): r
               for r in read_csv_rows(results / "a3" / "outlier_reversal_summary.csv") if r["group_size"] == "128"}
    clean = density[("4", 0.0, "group128_quant")]
    drop = 1 - float(clean["method_mse"]) / float(clean["minmax_mse"])
    source = "a3/outlier_reversal_summary.csv"
    add("TV1", "TV1", "Laplace sạch, INT4: Group128 giảm MSE ≥ 50% so với MinMax (30 seed)", f"giảm {100 * drop:.1f}%",
        drop >= 0.5, source)
    # Dự đoán này cần phương án đã bỏ: phán quyết lấy từ lưu trữ.
    old = frozen_verdicts(config, ("TV2",))[0]
    add("TV2", "TV2", old["prediction"], old["measured"], old["verdict"] == "correct", "data/lich_su/phan_quyet_cu.csv")
    shifts = [s for s in read_csv_rows(results / "a3" / "midpoint_shift.csv") if float(s["midrange_over_span"]) > 0]
    wins = sum(float(s["asymmetric_mse"]) < float(s["symmetric_mse"]) for s in shifts)
    add("TV3", "TV3", "Mọi điểm có độ lệch tâm dương đều ưu tiên Asym", f"Asym thấp hơn ở {wins}/{len(shifts)} điểm",
        wins == len(shifts), "a3/midpoint_shift.csv")
    r = density[("8", 4.0, "group128_quant")]
    gap = abs(float(r["method_mse"]) / float(r["minmax_mse"]) - 1)
    add("TV4", "TV4", "p = 1/32, 8σ: > 95% nhóm chứa ngoại lai và MSE Group128 trong 5% của MinMax",
        f"{100 * float(r['groups_hit']):.1f}% nhóm, chênh MSE {100 * gap:.1f}%",
        float(r["groups_hit"]) > 0.95 and gap <= 0.05, source)
    return rows, sweep
