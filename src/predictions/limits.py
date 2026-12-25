"""Những hạn chế của kết quả chính nặng đến đâu? Phát lại bốn thí nghiệm GPU và chấm H1–H12.

Đầu vào: ``data/saved_runs/{output_split,grids,thresholds,generalize}`` (mã GPU ở ``src/gpu``), ``report/du_doan_han_che.md``.
Đầu ra: ``results/a3/limits_*.csv``.
Phụ trách: TV3.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only gpu_limits``
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.core.config import Config
from src.core.io import aligned, read_json, save_tables, verify_inventory
from src.core.uncertainty import PairedDocuments, t_quantile
from src.predictions.limits_verdicts import score_limits

PAIRS = (("sinq128", "group128_asym"), ("group128_asym", "group128_quant"), ("sinq128", "group128_quant"))
PARTS = ("size", "place", "correlation")


def load_study(config: Config, name: str) -> dict[str, dict]:
    """Các phần của lượt đã lưu của thí nghiệm ``name``, sau khi kiểm SHA-256."""
    folder = config.path("snapshots") / config["limits"][name]
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    return {file.removesuffix(".json"): read_json(folder / file) for file in files}


def split_rows(split: list[dict]) -> tuple[list[dict], list[dict]]:
    """Mỗi ma trận: ba phần sai số đầu ra của SINQ128 và Group128 so với Asym; và bản tóm tắt trung vị.

    ``d_*`` là hiệu của từng phần chia cho sai số đầu ra của Asym ở cùng ma trận, nên ba hiệu cộng lại bằng tỉ số sai số trừ 1.
    """
    by = {(r["tensor"], r["method"]): r for r in split}
    rows = []
    for tensor in dict.fromkeys(r["tensor"] for r in split):
        base = by[(tensor, "group128_asym")]
        for method in ("sinq128", "group128_quant"):
            r = by[(tensor, method)]
            rows.append(dict(tensor=tensor, projection=tensor.split(".")[-2], method=method, kurtosis=r["kurtosis"],
                             output_ratio=r["rest_total"] / base["rest_total"], mse_ratio=r["sse"] / base["sse"],
                             **{f"d_{p}": (r[f"rest_{p}"] - base[f"rest_{p}"]) / base["rest_total"] for p in PARTS},
                             asym_place=base["rest_place"] / base["rest_total"],
                             asym_correlation=base["rest_correlation"] / base["rest_total"]))
    summary = []
    for method in ("sinq128", "group128_quant"):
        for name in ("all", *dict.fromkeys(r["projection"] for r in rows)):
            chosen = [r for r in rows if r["method"] == method and name in ("all", r["projection"])]
            medians = {f"median_{k}": float(np.median([r[k] for r in chosen])) for k in
                       ("output_ratio", "mse_ratio", "d_size", "d_place", "d_correlation")}
            summary.append(dict(method=method, projection=name, tensors=len(chosen), **medians,
                                output_lower=sum(r["output_ratio"] < 1 for r in chosen),
                                place_lower=sum(r["d_place"] < 0 for r in chosen)))
    return rows, summary


def score_rows(study: str, where: str, results: dict[str, dict], analysis: dict, reference: str = "") -> list[dict]:
    """ΔNLL so với FP32 của mọi biến thể trong một lượt chấm; có ``reference`` thì thêm hiệu so với biến thể đó."""
    paired, rows = PairedDocuments(results, analysis), []
    for name, score in results.items():
        if name == "fp32_reference":
            continue
        point, boot = paired.gap(name)
        low, high = paired.ci(boot)
        row = dict(study=study, where=where, variant=name, ppl=score["ppl"], mse=score["mse"], tokens=score["total_tokens"],
                   documents=len(score["doc_stats"]), dnll=float(point), dnll_low=low, dnll_high=high)
        base = reference or (f'{name.split("@")[0]}@100' if "@" in name else "")
        if base in results and base != name:
            gap, gap_boot = paired.gap(name, base)
            row.update(reference=base, gap=float(gap), gap_low=paired.ci(gap_boot)[0], gap_high=paired.ci(gap_boot)[1])
        rows.append(row)
    return rows


def pair_rows(where: str, results: dict[str, dict], analysis: dict) -> list[dict]:
    """Hiệu ΔNLL giữa từng cặp phương án ở P100 trong một bối cảnh, CI ghép cặp theo tài liệu."""
    paired, rows = PairedDocuments(results, analysis), []
    for a, b in PAIRS:
        point, boot = paired.gap(f"{a}@100", f"{b}@100")
        low, high = paired.ci(boot)
        rows.append(dict(where=where, first=a, second=b, gap=float(point), gap_low=low, gap_high=high))
    return rows


def grid_tables(parts: dict[str, dict], analysis: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """Từng lưới; độ lệch chuẩn giữa các lưới của mỗi phương án; và hiệu giữa hai phương án ghép cặp theo lưới.

    Khoảng ``t`` chỉ gồm dao động giữa các lưới; khoảng ``both`` bốc lại cả lưới lẫn tài liệu.
    """
    reference = {m: [d["nll"] for d in p["evaluation"]["fp32_reference"]["doc_stats"]] for m, p in parts.items()}
    if not all(np.allclose(v, next(iter(reference.values())), rtol=1e-6) for v in reference.values()):
        raise ValueError("The three containers disagree on the FP32 reference")
    rows, nll, tokens = [], {}, None
    for method, part in parts.items():
        paired = PairedDocuments(part["evaluation"], analysis)
        tokens = paired.tokens
        names = [n for n in part["evaluation"] if n != "fp32_reference"]
        for name in names:
            rows.append(dict(method=method, grid=name, dnll=float(paired.gap(name)[0]), mse=part["evaluation"][name]["mse"]))
        nll[method] = np.array([paired.nll(n) for n in names if n != "base"])
    noise = []
    for method in parts:
        values = np.array([r["dnll"] for r in rows if r["method"] == method and r["grid"] != "base"])
        noise.append(dict(method=method, grids=len(values), mean=float(values.mean()), sd=float(values.std(ddof=1)),
                          lowest=float(values.min()), highest=float(values.max()),
                          base=next(r["dnll"] for r in rows if (r["method"], r["grid"]) == (method, "base"))))
    return rows, noise, [_grid_pair(a, b, nll, tokens, rows, analysis) for a, b in PAIRS]


def _grid_pair(a: str, b: str, nll: dict[str, np.ndarray], tokens: np.ndarray, rows: list[dict], analysis: dict) -> dict[str, Any]:
    """Một dòng so hai phương án trên mọi lưới."""
    difference = nll[a] - nll[b]  # (lưới, tài liệu)
    each = difference.sum(axis=1) / tokens.sum()
    count, alpha = len(each), (1 - analysis["confidence"]) / 2
    half = t_quantile(1 - alpha, count - 1) * each.std(ddof=1) / np.sqrt(count)
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    boot = []
    for _ in range(analysis["bootstrap_samples"]):
        grids, documents = rng.integers(count, size=count), rng.integers(tokens.size, size=tokens.size)
        boot.append(difference[grids][:, documents].sum() / (count * tokens[documents].sum()))
    low, high = np.quantile(boot, [alpha, 1 - alpha])
    base = {r["method"]: r["dnll"] for r in rows if r["grid"] == "base"}
    one, two = (nll[m].sum(axis=1) for m in (a, b))
    return dict(first=a, second=b, grids=count, mean=float(each.mean()), sd=float(each.std(ddof=1)), t_low=float(each.mean() - half),
                t_high=float(each.mean() + half), both_low=float(low), both_high=float(high), base=base[a] - base[b],
                same_seed_lower=int((each < 0).sum()), cross_pairs=count**2, cross_lower=int((one[:, None] < two[None, :]).sum()))


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi mọi bảng ``limits_*.csv`` và phán quyết H1–H12; trả các biến thể đã chấm cho ``ket_qua.csv``."""
    analysis = config["analysis"]
    split = load_study(config, "output_split")["output_split"]
    split_table, split_summary = split_rows(split["split"])
    grids, noise, grid_pairs = grid_tables(load_study(config, "grids"), analysis)
    thresholds, contexts = load_study(config, "thresholds"), load_study(config, "generalize")
    scores = score_rows("output_split", "Qwen3-1.7B-Base/WikiText-2", split["evaluation"], analysis, "sinq128")
    for part, where in (("choose", "Qwen3-1.7B-Base/WikiText-2 validation"), ("confirm", "Qwen3-1.7B-Base/WikiText-2")):
        scores += score_rows(f"thresholds_{part}", where, thresholds[part]["evaluation"], analysis)
    pairs = []
    for part, where in (("model", "SmolLM2-1.7B/WikiText-2"), ("text", "Qwen3-1.7B-Base/C4")):
        scores += score_rows("generalize", where, contexts[part]["evaluation"], analysis)
        pairs += pair_rows(where, contexts[part]["evaluation"], analysis)
    gate = float(config["output_split"]["kurtosis_threshold"])
    tables = dict(limits_split=split_table, limits_split_summary=split_summary, limits_scores=aligned(scores), limits_grids=grids,
                  limits_grid_noise=noise, limits_grid_pairs=grid_pairs, limits_context_pairs=pairs)
    tables["limits_verdicts"] = score_limits(config["limits_criteria"], tables, gate)
    save_tables(config.path("results") / "a3", tables)
    return {"scores": scores, "grids": [dict(r, tokens=scores[0]["tokens"]) for r in grids]}
