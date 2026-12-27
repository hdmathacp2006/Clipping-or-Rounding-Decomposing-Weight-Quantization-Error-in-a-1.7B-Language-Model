"""Vì sao P99,9 hại mô hình hơn P100? Phát lại lượt GPU, chấm P1–P7 và thử luật zero-point trên 196 ma trận.

Đầu vào: ``data/saved_runs/mechanism`` (mã GPU ở ``src/gpu/threshold_mechanism.py``).
Đầu ra: ``results/a3/mechanism_*.csv``, ``tensor_decision*.csv``.
Phụ trách: TV4.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only gpu_mechanism``
"""
from __future__ import annotations

import math

import numpy as np

from src.core.config import Config
from src.core.io import read_json, save_tables, verify_inventory
from src.core.scoring import spearman, winners
from src.experiments.switch_point import bit_penalty, predicted_asym_ratio
from src.quant.strategies import STRATEGY_NAMES

CURRENT_VARIANTS = ("p", "asym", "minmax", "group128", "sinq")  # tên biến thể của bốn phương án; p99, p100...: Group128


def load_snapshot(config: Config, key: str = "snapshot") -> dict[str, dict]:
    """Các phần của một lượt đã lưu, sau khi kiểm SHA-256."""
    folder = config.path("snapshots") / config["mechanism"][key]
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    return {name.removesuffix(".json"): read_json(folder / name) for name in files}


def scored_tokens(runs: dict[str, dict]) -> int:
    """Số token đứng sau mọi ΔNLL của nghiên cứu này."""
    return runs["curve"]["result"]["fp32_reference"]["total_tokens"]


def variant_table(config: Config, runs: dict[str, dict]) -> tuple[list[dict], dict]:
    """ΔNLL của từng biến thể so với FP32 và so với P100, dùng chung một bộ mẫu bootstrap ghép cặp."""
    analysis = config["analysis"]
    alpha = (1 - analysis["confidence"]) / 2
    parts = {part: run["result"] for part, run in runs.items() if part != "layers"}
    first = next(iter(parts.values()))
    nll = lambda score: np.array([d["nll"] for d in score["doc_stats"]])
    tokens = np.array([d["tokens"] for d in first["fp32_reference"]["doc_stats"]], dtype=float)
    draws = np.random.default_rng(analysis["bootstrap_seed"]).integers(
        tokens.size, size=(analysis["bootstrap_samples"], tokens.size))
    total = tokens[draws].sum(axis=1)
    base, p100 = nll(first["fp32_reference"]), nll(first["p100_full"])
    rows, boots = [], {}
    for part, result in parts.items():
        # Container nào cũng chấm lại FP32 và P100: chúng phải khớp thì mới được so chéo.
        if not (np.allclose(nll(result["fp32_reference"]), base, rtol=1e-6)
                and np.allclose(nll(result["p100_full"]), p100, rtol=1e-6)):
            raise ValueError(f"Part {part} disagrees on the FP32 or P100 reference")
        for name, score in result.items():
            if name == "fp32_reference" or name in boots:
                continue
            if [d["tokens"] for d in score["doc_stats"]] != tokens.astype(int).tolist():
                raise ValueError(f"{name}: per-document token counts differ from FP32")
            values = nll(score)
            boot, gap = ((values - ref)[draws].sum(axis=1) / total for ref in (base, p100))
            boots[name] = gap
            (low, high), (gap_low, gap_high) = (np.quantile(b, [alpha, 1 - alpha]) for b in (boot, gap))
            rows.append(dict(part=part, variant=name, kind=score["job"]["kind"], ppl=score["ppl"], mse=score["mse"],
                             dnll=float((values - base).sum() / tokens.sum()), dnll_low=float(low), dnll_high=float(high),
                             gap_to_p100=float((values - p100).sum() / tokens.sum()),
                             gap_low=float(gap_low), gap_high=float(gap_high)))
    return rows, boots


def layer_table(runs: dict[str, dict]) -> list[dict]:
    """MSE trọng số và sai số đầu ra với đầu vào thật của từng biến thể, trung bình trên 196 tầng."""
    errors = runs["layers"]["result"]["errors"]
    sigma2 = {r["tensor"]: r["sigma"] ** 2 for r in runs["layers"]["result"]["traits"]}
    p100 = {r["tensor"]: r for r in errors if r["variant"] == "p100_full"}
    rows = []
    for name in dict.fromkeys(r["variant"] for r in errors if r["variant"].startswith(CURRENT_VARIANTS)):
        subset = [r for r in errors if r["variant"] == name]
        relative = np.array([r["out_rest"] / r["signal_rest"] for r in subset])
        reference = np.array([p100[r["tensor"]]["out_rest"] / p100[r["tensor"]]["signal_rest"] for r in subset])
        sse = sum(r["sse"] for r in subset)
        rows.append(dict(
            variant=name, tensors=len(subset), mse=sse / sum(r["n"] for r in subset),
            mean_relative_mse=float(np.mean([r["sse"] / r["n"] / sigma2[r["tensor"]] for r in subset])),
            mean_output_error=float(relative.mean()), median_output_error=float(np.median(relative)),
            output_error_first=float(np.mean([r["out_first"] / r["signal_first"] for r in subset])),
            mean_ratio_to_p100=float(np.mean(relative / reference)),
            worse_than_p100=int(np.sum(relative > reference)),
            top_dims_share_of_output=float(np.mean([r["out_rest_top_dims"] / r["out_rest"] for r in subset if r["out_rest"]] or [0.0])),
            top_dims_share_of_sse=sum(r["sse_top_dims"] for r in subset) / sse if sse else 0.0,
            mean_gain=float(np.mean([r["gain"] for r in subset]))))
    return rows


def real_input_k(runs: dict[str, dict]) -> list[dict]:
    """Sai số đầu ra trên mỗi đơn vị MSE, phần cắt chia phần làm tròn, với đầu vào thật của từng tầng."""
    errors = {(r["variant"], r["tensor"]): r for r in runs["layers"]["result"]["errors"]}
    rows = []
    for tensor in dict.fromkeys(t for _, t in errors):
        clip, rnd = (errors[(f"p99.75_{kind}_sources", tensor)] for kind in ("clip_only", "round_only"))
        if clip["sse"]:
            rows.append(dict(method="p99.75", tensor=tensor, projection=tensor.split(".")[-2],
                             clip_per_sse=clip["out_rest"] / clip["sse"], round_per_sse=rnd["out_rest"] / rnd["sse"],
                             k_output=(clip["out_rest"] / clip["sse"]) / (rnd["out_rest"] / rnd["sse"])))
    return rows


def decision_check(config: Config, runs: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """MSE của các phương án trên 196 ma trận, và luật zero-point: độ lệch tâm d có báo trước được không?

    Luật không có hệ số khớp: chọn Group128Asym nếu công thức theo d tiết kiệm nhiều MSE hơn mức mà 0,0625 bit thêm mỗi trọng số mua được.
    """
    extra = bit_penalty(config["quantization"]["group_size"])
    tolerance = float(config["holdout"]["tie_tolerance"])
    rows = []
    for t in runs["layers"]["result"]["traits"]:
        for bits in config["quantization"]["bits"]:
            mse = {m: t[f"mse_{m}_int{bits}"] for m in STRATEGY_NAMES if f"mse_{m}_int{bits}" in t}
            ratio = mse["group128_asym"] / mse["group128_quant"]
            predicted = predicted_asym_ratio(t["off_centre"], bits)
            rows.append(dict(tensor=t["tensor"], layer=int(t["tensor"].split(".")[2]), projection=t["tensor"].split(".")[-2],
                             bits=bits, max_abs_over_sigma=t["max_abs_over_sigma"], pG_ge_4sigma=t["pG_ge_4sigma"],
                             off_centre=t["off_centre"], winners="+".join(sorted(winners(mse, tolerance))),
                             minmax_over_group=mse["minmax"] / mse["group128_quant"], asym_over_sym=ratio,
                             predicted_asym_over_sym=predicted, asym_pays=ratio < extra, predicted_pays=predicted < extra))
    summary = []
    for bits in config["quantization"]["bits"]:
        part = [r for r in rows if r["bits"] == bits]
        ratios, against = ([r[key] for r in part] for key in ("asym_over_sym", "minmax_over_group"))
        summary.append(dict(bits=bits, tensors=len(part), rule_correct=sum(r["asym_pays"] == r["predicted_pays"] for r in part),
                            asym_pays=sum(r["asym_pays"] for r in part), min_asym_over_sym=min(ratios),
                            max_asym_over_sym=max(ratios), min_minmax_over_group=min(against),
                            median_minmax_over_group=float(np.median(against)),
                            min_off_centre=min(r["off_centre"] for r in part), max_off_centre=max(r["off_centre"] for r in part)))
    return rows, summary


def shuffle_check(variants: list[dict]) -> list[dict]:
    """Khoảng hại G nằm ngoài các lượt xáo bao xa, khi chỉ có bốn lượt (mô hình chuẩn, 3 bậc tự do)?

    ``sd_low``/``sd_high``: khoảng chi bình phương 95% của SD. ``t``/``p_one_sided``: G so với dự đoán cho một lượt xáo nữa. Cả hai hàm phân
    phối có công thức đóng ở 3 bậc tự do.
    """
    runs = np.array([r["gap_to_p100"] for r in variants if r["kind"] == "shuffled"])
    if len(runs) != 4:
        raise ValueError("The closed forms below hold for four shuffled runs")
    gap = next(r["gap_to_p100"] for r in variants if r["variant"] == "p99.9_full")
    mean, sd = float(runs.mean()), float(runs.std(ddof=1))

    def chi2_quantile(probability: float) -> float:
        """Phân vị của phân phối chi bình phương 3 bậc tự do, tìm bằng chia đôi."""
        low, high = 0.0, 50.0
        for _ in range(100):
            x = (low + high) / 2
            below = math.erf(math.sqrt(x / 2)) - math.sqrt(2 * x / math.pi) * math.exp(-x / 2) < probability
            low, high = (x, high) if below else (low, x)
        return low

    t = (gap - mean) / (sd * math.sqrt(1 + 1 / 4))
    u = t / math.sqrt(3)
    return [dict(runs=4, mean=mean, sd=sd, sd_low=sd * math.sqrt(3 / chi2_quantile(0.975)),
                 sd_high=sd * math.sqrt(3 / chi2_quantile(0.025)), gap=gap, t=t,
                 p_one_sided=0.5 - (u / (1 + u * u) + math.atan(u)) / math.pi)]


def score_predictions(config: Config, variants: list[dict], layers: list[dict], decision: list[dict]) -> list[dict]:
    """Phán quyết P1–P7 của ``report/giao_thuc_P999.md``."""
    v, limit = {r["variant"]: r for r in variants}, config["mechanism"]["criteria"]
    layer = {r["variant"]: r for r in layers}
    gap = v["p99.9_full"]["gap_to_p100"]
    shuffled = np.array([r["gap_to_p100"] for r in variants if r["kind"] == "shuffled"])
    recovered = 1 - v["p99.9_exact_top"]["gap_to_p100"] / gap
    projections = {r["variant"].rsplit("only_", 1)[1]: r["gap_to_p100"] / gap for r in variants if r["kind"] == "projection"}
    largest = max(projections, key=projections.get)
    curve = {r["variant"]: r["dnll"] for r in variants if r["kind"] == "full"}
    lowest = min(curve, key=curve.get)
    common = [name for name in v if name in layer and v[name]["kind"] in ("full", "factor", "exact_top", "shuffled")]
    # 17 biến thể của lượt chính; lượt định vị không đo theo tầng
    harm = np.array([v[n]["dnll"] for n in common])
    rho_out = spearman(np.array([layer[n]["mean_output_error"] for n in common]), harm)
    rho_mse = spearman(np.array([layer[n]["mse"] for n in common]), harm)
    # P7 viết trước khi có SINQ128: so Asym với MinMax và Group128.
    asym = sum(r["asym_over_sym"] < min(1, r["minmax_over_group"]) for r in decision if r["bits"] == 4)
    out, ref = layer["p99.9_full"]["mean_output_error"], layer["p100_full"]["mean_output_error"]
    rows = [
        ("P1", "Độ lệch chuẩn ΔNLL của 4 lượt xáo ≥ 0,02", f"{shuffled.std(ddof=1):.4f}", shuffled.std(ddof=1) >= limit["p1_sd"]),
        ("P2", "Giữ đỉnh lấy lại ≥ 50% G; xáo tệ hơn P100 ≥ 0,5·G",
         f"giữ đỉnh lấy lại {100 * recovered:.0f}%; xáo trung bình {shuffled.mean() / gap:.2f}·G",
         recovered >= limit["p2_recovered"] and shuffled.mean() >= limit["p2_shuffled"] * gap),
        ("P3", "Một phép chiếu chiếm ≥ 50% G", f"lớn nhất: {largest} {100 * projections[largest]:.0f}%",
         projections[largest] >= limit["p3_share"]),
        ("P4", "Sai số đầu ra trung bình 196 lớp ở P99,9 cao hơn P100", f"{out:.5f} so với {ref:.5f}", out > ref),
        ("P5", "ΔNLL thấp nhất ở P100 trong 6 ngưỡng", f"thấp nhất ở {lowest.removesuffix('_full').upper()}", lowest == "p100_full"),
        ("P6", "Spearman(sai số đầu ra, ΔNLL) > Spearman(MSE, ΔNLL)", f"{rho_out:.3f} so với {rho_mse:.3f} trên {len(common)} biến thể",
         rho_out > rho_mse),
        ("P7", "Asym có MSE INT4 thấp nhất ở ≥ 190/196 tensor", f"{asym}/196", asym >= limit["p7_matrices"])]
    return [dict(prediction=c, statement=s, measured=m, verdict="Đúng" if ok else "Sai") for c, s, m, ok in rows]


def local_layers(config: Config, runs: dict[str, dict], variants: list[dict]) -> list[dict]:
    """Từng tầng của phép chiếu được theo dõi: ΔNLL khi chỉ tầng đó dùng P99,9, cạnh sai số đầu ra của nó."""
    name = config["mechanism"]["local_projection"]
    v = {r["variant"]: r for r in variants}
    whole, gap = v[f"p99.9_only_{name}"]["gap_to_p100"], v["p99.9_full"]["gap_to_p100"]
    error = {(r["variant"], r["tensor"]): r["out_rest"] / r["signal_rest"] for r in runs["layers"]["result"]["errors"]}
    rows = []
    for layer in range(int(config["model"]["layers"])):
        r, tensor = v[f"p99.9_only_{name}_L{layer}"], f"model.layers.{layer}.mlp.{name}.weight"
        before, after = error["p100_full", tensor], error["p99.9_full", tensor]
        rows.append(dict(layer=layer, gap_to_p100=r["gap_to_p100"], gap_low=r["gap_low"], gap_high=r["gap_high"],
                         share_of_projection=r["gap_to_p100"] / whole, share_of_gap=r["gap_to_p100"] / gap,
                         output_error_p100=before, output_error_p999=after, output_error_ratio=after / before))
    return rows


def predictor_ranks(config: Config, runs: dict[str, dict], variants: list[dict], layers: list[dict]) -> list[dict]:
    """Spearman giữa ba thước đo sai số rẻ và ΔNLL, trên các biến thể có cả hai."""
    v = {r["variant"]: r["dnll"] for r in variants if r["kind"] in ("full", "factor", "exact_top", "shuffled")}
    by_name = {r["variant"]: r for r in layers if r["variant"] in v}
    last = f"model.layers.{int(config['model']['layers']) - 1}.mlp.{config['mechanism']['local_projection']}.weight"
    final = {r["variant"]: r["out_rest"] / r["signal_rest"] for r in runs["layers"]["result"]["errors"] if r["tensor"] == last}
    harm = np.array([v[n] for n in by_name])
    measures = {"weight_mse": [r["mse"] for r in by_name.values()],
                "mean_output_error": [r["mean_output_error"] for r in by_name.values()],
                "last_layer_output_error": [final[n] for n in by_name]}
    return [dict(predictor=k, variants=len(harm), spearman=spearman(np.array(x), harm)) for k, x in measures.items()]


def score_local(config: Config, variants: list[dict]) -> list[dict]:
    """Q1-Q4 of report/giao_thuc_P999.md, section "Lượt định vị"."""
    m, limit = config["mechanism"], config["mechanism"]["criteria"]
    name, suspect = m["local_projection"], m["local_suspect"]
    v = {r["variant"]: r["gap_to_p100"] for r in variants}
    gap, whole = v["p99.9_full"], v[f"p99.9_only_{name}"]
    alone = {r["variant"].rsplit("_L", 1)[1]: r["gap_to_p100"] for r in variants if r["kind"] == "layer"}
    share, total = alone[str(suspect)] / whole, sum(alone.values()) / whole
    without, recovered = v[f"p99.9_except_{name}"] / gap, 1 - v[f"p99.9_except_{name}_L{suspect}"] / gap
    top = max(alone, key=alone.get)
    rows = [
        ("Q1", f"Riêng {name} lớp {suspect} gây ≥ 25% khoảng chênh của {name}",
         f"{share:.1%} (lớn nhất: lớp {top}, {alone[top] / whole:.1%})", share >= limit["q1_share"]),
        ("Q2", f"Tổng 28 khoảng chênh một lớp nằm trong ±25% của {name}", f"{total:.2f} lần", abs(total - 1) <= limit["q2_deviation"]),
        ("Q3", f"P99,9 trừ {name} còn ≤ 0,45·G", f"{without:.2f}·G", without <= limit["q3_rest"]),
        ("Q4", f"Bỏ {name} lớp {suspect} lấy lại ≤ 35% G", f"{recovered:.1%}", recovered <= limit["q4_recovered"])]
    return [dict(prediction=c, statement=s, measured=t, verdict="Đúng" if ok else "Sai") for c, s, t, ok in rows]


def mechanism_tables(config: Config) -> dict[str, list[dict]]:
    """Mọi bảng của nghiên cứu P99,9, theo tên tệp CSV."""
    runs = load_snapshot(config)
    variants, _ = variant_table(config, {**runs, **load_snapshot(config, "local_snapshot")})
    layers = layer_table(runs)
    decision, summary = decision_check(config, runs)
    return {"mechanism_local_layers": local_layers(config, runs, variants),
            "mechanism_predictors": predictor_ranks(config, runs, variants, layers),
            "mechanism_variants": variants, "mechanism_shuffle": shuffle_check(variants), "mechanism_layers": layers, "mechanism_k_output": real_input_k(runs),
            "tensor_decision": decision, "tensor_decision_summary": summary,
            "mechanism_verdicts": score_predictions(config, variants, layers, decision) + score_local(config, variants)}


def run(config: Config) -> dict:
    """Ghi ``mechanism_*.csv`` và ``tensor_decision*.csv`` vào ``results/a3``; trả các biến thể và số token đã chấm."""
    tables = mechanism_tables(config)
    save_tables(config.path("results") / "a3", tables)
    return {"variants": tables["mechanism_variants"], "tokens": scored_tokens(load_snapshot(config))}
