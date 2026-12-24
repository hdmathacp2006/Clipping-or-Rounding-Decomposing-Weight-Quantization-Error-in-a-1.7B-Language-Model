"""SINQ128 on the model: output error of all 196 matrices with real inputs, and predictions S2-S4.

The rules below follow ``report/du_doan_sinq.md`` and were written before the GPU run they score. Until
``mechanism.layer_snapshot`` and a matrix run with SINQ128 exist, the three verdicts stay ``untested``.
"""
from __future__ import annotations

import numpy as np

from src.config import Config
from src.io import read_csv_rows, read_json, save_table, verify_inventory
from src.scoring import verdict


def output_errors(layers: dict) -> list[dict]:
    """Relative output error of SINQ128 and Group128Asym per matrix, next to the link between columns and inputs."""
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
    """Per bit width, over all matrices and per projection."""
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
    """S2 from the output errors, S3 and S4 from the paired document intervals; missing runs give no entry."""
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


def score_model(config: Config) -> list[dict]:
    """Write ``sinq_output*.csv`` when the layer run exists and complete ``sinq_verdicts.csv``."""
    folder, rows = config.path("results") / "a3", []
    if "layer_snapshot" in config["mechanism"]:
        source = config.path("snapshots") / config["mechanism"]["layer_snapshot"]
        verify_inventory(source, read_json(source / "manifest.json")["files"])
        rows = output_errors(read_json(source / "layers.json")["result"])
        save_table(folder / "sinq_output.csv", rows)
        save_table(folder / "sinq_output_summary.csv", output_summary(rows))
    paths = sorted(config.path("results").glob("matrix/*/full/paired_ci.csv"))
    found = model_verdicts(config, rows, [r for path in paths for r in read_csv_rows(path)])
    verdicts = [{**r, **found.get(r["experiment"], {})} for r in read_csv_rows(folder / "sinq_verdicts.csv")]
    save_table(folder / "sinq_verdicts.csv", sorted(verdicts, key=lambda r: r["experiment"]))
    return verdicts
