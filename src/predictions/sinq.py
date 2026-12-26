"""SINQ128 trên mô hình: sai số đầu ra của 196 ma trận với đầu vào thật, và phán quyết S1–S6.

Luật chấm theo ``report/du_doan_sinq.md``, viết trước lượt GPU mà nó chấm. Chưa có bản lưu thì S2–S4 là ``untested``.
Phụ trách: TV3.
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.io import read_csv_rows, read_json, read_numbers, save_table, save_tables, verify_inventory
from src.core.scoring import verdict


def output_errors(layers: dict) -> list[dict]:
    """Sai số đầu ra tương đối của SINQ128 và Group128Asym ở từng ma trận, cạnh liên hệ giữa cột trọng số và đầu vào."""
    errors = {(r["variant"], r["tensor"]): r for r in layers["errors"]}
    fit = {r["tensor"]: r for r in layers["columns"]}
    rows = []
    for variant, tensor in errors:
        if not variant.startswith("sinq128_int"):
            continue
        bits = int(variant.removeprefix("sinq128_int"))
        sinq, asym = errors[variant, tensor], errors[f"group128_asym_int{bits}", tensor]
        rows.append(dict(tensor=tensor, projection=tensor.split(".")[-2], bits=bits,
                         output_error_asym=asym["out_rest"] / asym["signal_rest"],
                         output_error_sinq=sinq["out_rest"] / sinq["signal_rest"],
                         output_ratio=sinq["out_rest"] / asym["out_rest"], mse_ratio=sinq["sse"] / asym["sse"],
                         column_input_r2=fit[tensor]["r2"], column_input_spearman=fit[tensor]["spearman"],
                         column_input_slope=fit[tensor]["slope"]))
    return rows


def output_summary(rows: list[dict]) -> list[dict]:
    """Tóm tắt theo số bit, trên mọi ma trận và theo từng phép chiếu."""
    out = []
    for bits, projection in dict.fromkeys((r["bits"], p) for r in rows for p in ("all", r["projection"])):
        part = [r for r in rows if r["bits"] == bits and projection in ("all", r["projection"])]
        median = lambda key: float(np.median([r[key] for r in part]))
        out.append(dict(bits=bits, projection=projection, tensors=len(part),
                        output_lower=sum(r["output_ratio"] < 1 for r in part), mse_lower=sum(r["mse_ratio"] < 1 for r in part),
                        output_lower_while_mse_higher=sum(r["output_ratio"] < 1 < r["mse_ratio"] for r in part),
                        median_output_ratio=median("output_ratio"), median_mse_ratio=median("mse_ratio"),
                        median_column_input_r2=median("column_input_r2"),
                        median_column_input_spearman=median("column_input_spearman")))
    return out


def model_verdicts(config: Config, rows: list[dict], intervals: list[dict]) -> dict[str, dict]:
    """S2 từ sai số đầu ra; S3, S4 từ CI ghép cặp theo tài liệu. Thiếu lượt nào thì không có mục đó."""
    c, found = config["a3"]["sinq_criteria"], {}
    int4 = [r for r in rows if r["bits"] == 4]
    if int4:
        lower = sum(r["output_ratio"] < 1 for r in int4)
        found["S2"] = dict(measured=f"SINQ128 thấp hơn ở {lower}/{len(int4)} ma trận", verdict=verdict(lower >= c["s2_matrices"]))
    for name, bits in (("S3", 4), ("S4", 8)):
        for r in intervals:
            if (r["first"], r["second"]) == (f"group128_asym_int{bits}", f"sinq128_int{bits}"):
                delta, low, high = (float(r[k]) for k in ("delta_nll_per_token", "ci_low", "ci_high"))
                holds = high < 0 if name == "S3" else abs(delta) <= c["s4_nll"]
                found[name] = dict(measured=f"NLL(SINQ128) − NLL(Asym) = {delta:+.4f} [{low:+.4f}; {high:+.4f}]", verdict=verdict(holds))
    return found


def sinq_verdicts(config: Config, trace: list[dict], summary: list[dict], reversal: list[dict]) -> list[dict]:
    """S1, S5, S6 so với các cận ghi trong ``report/du_doan_sinq.md``."""
    c = config["a3"]["sinq_criteria"]
    held = [r for r in trace if (r["tile_set"], r["bits"]) == ("tiles_holdout", 4)]
    lower = sum(r["mse_sinq128"] < r["mse_group128_asym"] for r in held)
    best = next(r for r in summary if (r["bits"], r["granularity"]) == (4, "sinq"))
    equal, spread = (next(r for r in reversal if (r["axis"], r["column_ratio"]) == ("column_ratio", ratio))
                     for ratio in c["s6_ratios"])
    ci = lambda r: f'Δ MSE {r["delta_mse"]:.3g} [{r["ci_low"]:.3g}; {r["ci_high"]:.3g}]'
    return [
        dict(experiment="S1", owner="ThanhVien3",
             prediction="INT4, tập giữ lại: SINQ128 không luôn giảm MSE trọng số so với Group128Asym",
             measured=f"SINQ128 thấp hơn ở {lower}/{len(held)} mảnh", verdict=verdict(lower < c["s1_tiles"])),
        dict(experiment="S5", owner="ThanhVien3",
             prediction="INT4: trung vị phân vị tối ưu của SINQ128 trong [P99; P99,9], làm tròn trên 50 % MSE",
             measured=f'trung vị P{100 * best["median_p"]:.2f}, làm tròn {100 * best["median_round_share"]:.1f} %',
             verdict=verdict(c["s5_percentiles"][0] <= best["median_p"] <= c["s5_percentiles"][1]
                             and best["median_round_share"] > c["s5_round_share"])),
        dict(experiment="S6", owner="ThanhVien3",
             prediction=f'κ = {c["s6_ratios"][0]}: SINQ128 không thấp hơn; κ = {c["s6_ratios"][1]}: thấp hơn',
             measured=f'κ = {c["s6_ratios"][0]}: {ci(equal)}; κ = {c["s6_ratios"][1]}: {ci(spread)}',
             verdict=verdict(equal["ci_high"] >= 0 and spread["ci_high"] < 0)),
        *(dict(experiment=e, owner="ThanhVien3", prediction=p, measured="chưa có lượt GPU trong data/saved_runs",
               verdict="untested")
          for e, p in (("S2", "INT4: sai số đầu ra của SINQ128 thấp hơn ở ≥ 118/196 ma trận"),
                       ("S3", "INT4: PPL của SINQ128 thấp hơn Group128Asym, CI ghép cặp dưới 0"),
                       ("S4", "INT8: chênh NLL/token trong ±0,005")))]


def score_sinq(config: Config) -> list[dict]:
    """Ghi ``sinq_output*.csv`` và ``sinq_verdicts.csv``: S1, S5, S6 từ số đo CPU, S2–S4 từ các lượt GPU đã lưu."""
    folder, rows = config.path("results") / "a3", []
    if "layer_snapshot" in config["mechanism"]:
        source = config.path("snapshots") / config["mechanism"]["layer_snapshot"]
        verify_inventory(source, read_json(source / "manifest.json")["files"])
        rows = output_errors(read_json(source / "layers.json")["result"])
        save_tables(folder, {"sinq_output": rows, "sinq_output_summary": output_summary(rows)})
    paths = sorted(config.path("results").glob("matrix/*/full/paired_ci.csv"))
    found = model_verdicts(config, rows, [r for path in paths for r in read_csv_rows(path)])
    measured = (read_numbers(folder / f"{name}.csv") for name in ("tiles_methods", "tiles_summary", "sinq_reversal"))
    verdicts = [{**r, **found.get(r["experiment"], {})} for r in sinq_verdicts(config, *measured)]
    save_table(folder / "sinq_verdicts.csv", sorted(verdicts, key=lambda r: r["experiment"]))
    return verdicts
