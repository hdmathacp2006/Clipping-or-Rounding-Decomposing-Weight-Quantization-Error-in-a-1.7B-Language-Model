"""Replay the P99.9 study (src/threshold_mechanism.py): tables, verdicts P1-P7 and the 196-tensor decision check."""
from __future__ import annotations

import math

import numpy as np

from src.config import Config
from src.io import read_json, verify_inventory
from src.scoring import spearman, winners

METHODS = ("minmax", "aciq_laplace", "group128_quant", "group128_asym")


def load_snapshot(config: Config, key: str = "snapshot") -> dict[str, dict]:
    folder = config.path("snapshots") / config["mechanism"][key]
    files = read_json(folder / "manifest.json")["files"]
    verify_inventory(folder, files)
    return {name.removesuffix(".json"): read_json(folder / name) for name in files}


def scored_tokens(runs: dict[str, dict]) -> int:
    """Tokens behind every dNLL of the study (``variant_table`` checks that all variants share them)."""
    return runs["curve"]["result"]["fp32_reference"]["total_tokens"]


def variant_table(config: Config, runs: dict[str, dict]) -> tuple[list[dict], dict]:
    """dNLL of every variant over FP32 and over P100, with one shared set of paired document resamples."""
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
        # FP32 and P100 are scored again in every container: they must agree before parts are compared.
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
    """Per variant: weight MSE and output error with real inputs, both relative and averaged over 196 layers."""
    errors = runs["layers"]["result"]["errors"]
    sigma2 = {r["tensor"]: r["sigma"] ** 2 for r in runs["layers"]["result"]["traits"]}
    p100 = {r["tensor"]: r for r in errors if r["variant"] == "p100_full"}
    rows = []
    for name in dict.fromkeys(r["variant"] for r in errors):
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
    """Output error per unit of weight MSE, clipping over rounding, with the real inputs of every layer."""
    errors = {(r["variant"], r["tensor"]): r for r in runs["layers"]["result"]["errors"]}
    rows = []
    for method in ("aciq", "p99.75"):
        for tensor in dict.fromkeys(t for _, t in errors):
            clip, rnd = (errors[(f"{method}_{kind}_sources", tensor)] for kind in ("clip_only", "round_only"))
            if clip["sse"]:
                rows.append(dict(method=method, tensor=tensor, projection=tensor.split(".")[-2],
                                 clip_per_sse=clip["out_rest"] / clip["sse"], round_per_sse=rnd["out_rest"] / rnd["sse"],
                                 k_output=(clip["out_rest"] / clip["sse"]) / (rnd["out_rest"] / rnd["sse"])))
    return rows


def decision_check(config: Config, runs: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    """Regret of each selection rule on the 196 full tensors; layers that built any rule are reported apart."""
    from src.block_studies import bit_penalty, posthoc_choice, predicted_asym_ratio, table_choice
    from src.io import read_csv_rows

    rule = config["a3"]["decision_rule"]
    fitted = float(read_csv_rows(config.path("results") / "a3" / "posthoc_rule_summary.csv")[0]["threshold"])
    used = {layer for name in ("blocks", "blocks_holdout", "blocks_posthoc") for layer in config[name]["layers"]}
    extra = bit_penalty(config["quantization"]["group_size"])
    tolerance = float(config["holdout"]["tie_tolerance"])
    rows = []
    for t in runs["layers"]["result"]["traits"]:
        layer = int(t["tensor"].split(".")[2])
        for bits in config["quantization"]["bits"]:
            mse = {m: t[f"mse_{m}_int{bits}"] for m in METHODS}
            best = min(mse.values())
            ratio = mse["group128_asym"] / mse["group128_quant"]
            choices = {
                "table": table_choice(t["max_abs_over_sigma"], t["pG_ge_4sigma"], rule),
                "posthoc": posthoc_choice(t["off_centre"], t["max_abs_over_sigma"], t["pG_ge_4sigma"], fitted, rule),
                "always_asym": "group128_asym"}
            row = dict(tensor=t["tensor"], layer=layer, projection=t["tensor"].split(".")[-2], bits=bits,
                       unseen=layer not in used, max_abs_over_sigma=t["max_abs_over_sigma"], pG_ge_4sigma=t["pG_ge_4sigma"],
                       off_centre=t["off_centre"], winners="+".join(sorted(winners(mse, tolerance))),
                       asym_over_sym=ratio, predicted_asym_over_sym=predicted_asym_ratio(t["off_centre"], bits),
                       asym_wins_per_bit=ratio < extra,
                       predicted_wins_per_bit=predicted_asym_ratio(t["off_centre"], bits) < extra)
            for name, choice in choices.items():
                row[f"{name}_choice"] = choice
                row[f"{name}_regret"] = mse[choice] / best - 1 if choice in mse else ""
            rows.append(row)
    summary = []
    for bits in config["quantization"]["bits"]:
        for scope in ("unseen", "all"):
            subset = [r for r in rows if r["bits"] == bits and (scope == "all" or r["unseen"])]
            for name in ("table", "posthoc", "always_asym"):
                decided = [r for r in subset if r[f"{name}_regret"] != ""]
                regret = np.array([r[f"{name}_regret"] for r in decided])
                summary.append(dict(bits=bits, scope=scope, rule=name, tensors=len(subset), decided=len(decided),
                                    correct=sum(r[f"{name}_choice"] in r["winners"].split("+") for r in decided),
                                    mean_regret=float(regret.mean()), max_regret=float(regret.max())))
    return rows, summary


def shuffle_check(variants: list[dict]) -> list[dict]:
    """How far G lies outside the shuffled runs, given how few there are (normal model, n = 4, so 3 degrees of freedom).

    ``sd_low``/``sd_high``: 95% chi-square interval of the SD. ``t``/``p_one_sided``: G against the prediction of one
    more shuffled run. Both distribution functions have closed forms at 3 degrees of freedom.
    """
    runs = np.array([r["gap_to_p100"] for r in variants if r["kind"] == "shuffled"])
    if len(runs) != 4:
        raise ValueError("The closed forms below hold for four shuffled runs")
    gap = next(r["gap_to_p100"] for r in variants if r["variant"] == "p99.9_full")
    mean, sd = float(runs.mean()), float(runs.std(ddof=1))

    def chi2_quantile(probability: float) -> float:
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
    """P1-P7 of report/giao_thuc_P999.md."""
    v = {r["variant"]: r for r in variants}
    layer = {r["variant"]: r for r in layers}
    gap = v["p99.9_full"]["gap_to_p100"]
    shuffled = np.array([r["gap_to_p100"] for r in variants if r["kind"] == "shuffled"])
    recovered = 1 - v["p99.9_exact_top"]["gap_to_p100"] / gap
    projections = {r["variant"].rsplit("only_", 1)[1]: r["gap_to_p100"] / gap for r in variants if r["kind"] == "projection"}
    largest = max(projections, key=projections.get)
    curve = {r["variant"]: r["dnll"] for r in variants if r["kind"] == "full"}
    lowest = min(curve, key=curve.get)
    common = [name for name in v if name in layer and v[name]["kind"] in ("full", "factor", "exact_top", "shuffled")]
    # 17 variants of the main run; the local follow-up has no layer measurements
    harm = np.array([v[n]["dnll"] for n in common])
    rho_out = spearman(np.array([layer[n]["mean_output_error"] for n in common]), harm)
    rho_mse = spearman(np.array([layer[n]["mse"] for n in common]), harm)
    asym = sum("group128_asym" in r["winners"].split("+") for r in decision if r["bits"] == 4)
    out, ref = layer["p99.9_full"]["mean_output_error"], layer["p100_full"]["mean_output_error"]
    rows = [
        ("P1", "Độ lệch chuẩn ΔNLL của 4 lượt xáo ≥ 0,02", f"{shuffled.std(ddof=1):.4f}", shuffled.std(ddof=1) >= 0.02),
        ("P2", "Giữ đỉnh lấy lại ≥ 50% G; xáo tệ hơn P100 ≥ 0,5·G",
         f"giữ đỉnh lấy lại {100 * recovered:.0f}%; xáo trung bình {shuffled.mean() / gap:.2f}·G",
         recovered >= 0.5 and shuffled.mean() >= 0.5 * gap),
        ("P3", "Một phép chiếu chiếm ≥ 50% G", f"lớn nhất: {largest} {100 * projections[largest]:.0f}%", projections[largest] >= 0.5),
        ("P4", "Sai số đầu ra trung bình 196 lớp ở P99,9 cao hơn P100", f"{out:.5f} so với {ref:.5f}", out > ref),
        ("P5", "ΔNLL thấp nhất ở P100 trong 6 ngưỡng", f"thấp nhất ở {lowest.removesuffix('_full').upper()}", lowest == "p100_full"),
        ("P6", "Spearman(sai số đầu ra, ΔNLL) > Spearman(MSE, ΔNLL)", f"{rho_out:.3f} so với {rho_mse:.3f} trên {len(common)} biến thể",
         rho_out > rho_mse),
        ("P7", "Asym có MSE INT4 thấp nhất ở ≥ 190/196 tensor", f"{asym}/196", asym >= 190)]
    return [dict(prediction=c, statement=s, measured=m, verdict="Đúng" if ok else "Sai") for c, s, m, ok in rows]


def local_layers(config: Config, runs: dict[str, dict], variants: list[dict]) -> list[dict]:
    """Per layer of the followed projection: dNLL when only that layer uses P99.9, next to its output error."""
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
    """Spearman of three cheap error measures with dNLL over the variants that have both."""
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
    m = config["mechanism"]
    name, suspect = m["local_projection"], m["local_suspect"]
    v = {r["variant"]: r["gap_to_p100"] for r in variants}
    gap, whole = v["p99.9_full"], v[f"p99.9_only_{name}"]
    alone = {r["variant"].rsplit("_L", 1)[1]: r["gap_to_p100"] for r in variants if r["kind"] == "layer"}
    share, total = alone[str(suspect)] / whole, sum(alone.values()) / whole
    without, recovered = v[f"p99.9_except_{name}"] / gap, 1 - v[f"p99.9_except_{name}_L{suspect}"] / gap
    top = max(alone, key=alone.get)
    rows = [
        ("Q1", f"Riêng {name} lớp {suspect} gây ≥ 25% khoảng chênh của {name}",
         f"{share:.1%} (lớn nhất: lớp {top}, {alone[top] / whole:.1%})", share >= 0.25),
        ("Q2", f"Tổng 28 khoảng chênh một lớp nằm trong ±25% của {name}", f"{total:.2f} lần", abs(total - 1) <= 0.25),
        ("Q3", f"P99,9 trừ {name} còn ≤ 0,45·G", f"{without:.2f}·G", without <= 0.45),
        ("Q4", f"Bỏ {name} lớp {suspect} lấy lại ≤ 35% G", f"{recovered:.1%}", recovered <= 0.35)]
    return [dict(prediction=c, statement=s, measured=t, verdict="Đúng" if ok else "Sai") for c, s, t, ok in rows]


def mechanism_tables(config: Config) -> dict[str, list[dict]]:
    runs = load_snapshot(config)
    variants, _ = variant_table(config, {**runs, **load_snapshot(config, "local_snapshot")})
    layers = layer_table(runs)
    decision, summary = decision_check(config, runs)
    return {"mechanism_local_layers": local_layers(config, runs, variants),
            "mechanism_predictors": predictor_ranks(config, runs, variants, layers),
            "mechanism_variants": variants, "mechanism_shuffle": shuffle_check(variants), "mechanism_layers": layers, "mechanism_k_output": real_input_k(runs),
            "tensor_decision": decision, "tensor_decision_summary": summary,
            "mechanism_verdicts": score_predictions(config, variants, layers, decision) + score_local(config, variants)}
