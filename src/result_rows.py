"""Rows of ``results/ket_qua.csv``: one function per experiment, joined in a fixed order by ``main_table``."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.config import Config
from src.reporting import method_label, result_row
from src.strategies import STRATEGY_NAMES

BLOCK_METHODS = {"tensor": "minmax", "group": "group128_quant", "group_asym": "group128_asym", "sinq": "sinq128"}
MATMUL_LABELS = {"float32": ("fp32_reference",), "float16_native": ("float16", "native"), "float16": ("float16",),
                 "bfloat16": ("bfloat16",), "int8_group": ("int8_group",), "int4_group": ("int4_group",),
                 "int4_group_blockwise": ("int4_group", "blockwise")}


def source_label(method: str, bits: int, kind: str) -> str:
    """``group128_p9975`` -> ``group128_quant/INT4/p9975_<kind>``, ``sinq64`` -> ``sinq128/INT4/g64_<kind>``: the
    method keeps its registered name (hence its owner), the threshold or the group size goes into the variant."""
    size_64 = {"group64_asym": "group128_asym", "sinq64": "sinq128"}
    if method in size_64:
        return method_label(f"{size_64[method]}_int{bits}", f"g64_{kind}")
    base, _, percentile = method.partition("_p")
    if percentile:
        return method_label(f'{ {"group128": "group128_quant"}.get(base, base)}_int{bits}', f"p{percentile}_{kind}")
    return method_label(f"{method}_int{bits}", kind)


def percentile_tag(percentile: float) -> str:
    """``0.9975`` -> ``p9975``, ``1.0`` -> ``p100`` (same tag as the decompose labels)."""
    return "p100" if percentile == 1.0 else "p" + repr(float(percentile)).removeprefix("0.")


def block_rows(config: Config, samples: str, curves: list[dict], minima: list[dict]) -> list[dict]:
    """Threshold curves on 21 real samples (main result: ``samples = "21 tiles"``): per-tensor MSE minimum, plus the median over tensors at every sweep point."""
    rows = [result_row(config, method_label(f'{BLOCK_METHODS[r["granularity"]]}_int{r["bits"]}'),
                       f'Qwen3-1.7B-Base/{samples}/minimum/{r["tensor"]}', r["n"], "weight_mse", r["mse_total"],
                       note=f'{r["granularity"]}; best percentile {r["percentile"]}; clip MSE {r["mse_clip"]:.4g}; '
                            f'round MSE {r["mse_round"]:.4g}')
            for r in minima]
    keys = sorted({(r["granularity"], r["bits"], r["percentile"]) for r in curves})
    for granularity, bits, percentile in keys:
        point = [r for r in curves if (r["granularity"], r["bits"], r["percentile"]) == (granularity, bits, percentile)]
        rows.append(result_row(config, method_label(f"{BLOCK_METHODS[granularity]}_int{bits}", percentile_tag(percentile)),
                               f"Qwen3-1.7B-Base/{samples}/median over tensors", sum(r["n"] for r in point),
                               "weight_mse", float(np.median([r["mse_total"] for r in point])),
                               note=f"{granularity}; percentile {percentile}; median over {len(point)} tensors; "
                                    "kich_co = total weights"))
    return rows


def fixture_rows(config: Config, methods: list[dict]) -> list[dict]:
    """Weight MSE of the three strategies without column scales on the k_proj fixture and its outlier copies."""
    return [result_row(config, method_label(f'{r["method"]}_int{r["bits"]}'), f'Qwen3-1.7B-Base/k_proj fixture/{r["case"]}',
                       r["n"], "weight_mse", r["mse_total"], note=f'c={r["threshold"]}') for r in methods]


def cost_rows(config: Config, complexity: list[dict], dequant: list[dict], matmul: list[dict]) -> list[dict]:
    """CPU time and memory of quantizing, decoding and multiplying."""
    bits = config["quantization"]["bits"][0]
    rows = [result_row(config, method_label(f'{r["method"]}_int{bits}'), f'CPU benchmark/{r["phase"]}', r["size"], "none",
                       thoi_gian_s=r["median_seconds"], bo_nho_byte=r["peak_rss_bytes"], note="median runtime; peak RSS")
            for r in complexity]
    rows += [result_row(config, method_label(r["format"]), "CPU benchmark/dequantize to FP32", r["size"], "none",
                        thoi_gian_s=r["median_seconds"], bo_nho_byte=r["stored_bytes"],
                        note="median runtime; stored payload bytes") for r in dequant]
    rows += [result_row(config, method_label(*MATMUL_LABELS[r["format"]]),
                        f'CPU benchmark/matmul {r["out_features"]}x{r["in_features"]} @ {r["tokens"]} tokens',
                        r["out_features"] * r["in_features"], "none", thoi_gian_s=r["median_seconds"],
                        bo_nho_byte=r["stored_bytes"],
                        note=f'decode + W @ X; relative output error {r["relative_output_error"]:.3g}') for r in matmul]
    return rows


def tile_rows(config: Config, trace: list[dict]) -> list[dict]:
    """Unclipped weight MSE of the four methods on every full-height tile, both sets."""
    return [result_row(config, method_label(f'{name}_int{r["bits"]}'), f'Qwen3-1.7B-Base/{r["tile_set"]}/{r["tensor"]}',
                       r["n"], "weight_mse", r[f"mse_{name}"], note=f'P100; lowest MSE: {r["winners"]}')
            for r in trace for name in STRATEGY_NAMES]


def balance_rows(config: Config, summary: list[dict]) -> list[dict]:
    """Counter-experiment of SINQ128: mean INT4 weight MSE over the paired seeds at every setting."""
    size = int(np.prod(config["a3"]["sinq_reversal"]["shape"]))
    bits = config["a3"]["decision_bits"]
    return [result_row(config, method_label(f"{name}_int{bits}"),
                       f'synthetic/{r["axis"]} ratio {r["column_ratio"]:g} amplitude {r["amplitude"]:g}', size, "weight_mse",
                       r["mean_mse_asym"] + (r["delta_mse"] if name == "sinq128" else 0.0),
                       note=f'mean of {r["seeds"]} seeds; SINQ128 - Asym {r["delta_mse"]:.4g} [{r["ci_low"]:.4g}, {r["ci_high"]:.4g}]')
            for r in summary for name in ("group128_asym", "sinq128")]


def decode_share_rows(config: Config, rounds: list[dict]) -> list[dict]:
    """E12: decode plus product time of every round."""
    shape = "x".join(map(str, config["holdout"]["e12"]["shape"]))
    return [result_row(config, method_label("group128_quant_int4", f'decode_t{r["tokens"]}_r{r["round"]}'),
                       f'CPU benchmark/E12 decode + matmul {shape} @ {r["tokens"]} tokens, round {r["round"]}',
                       r["tokens"], "none", thoi_gian_s=r["decode_seconds"] + r["matmul_seconds"],
                       note=f'E12 decode + W @ X; relative output error {r["relative_error"]:.3g}') for r in rounds]


def threshold_rows(config: Config, variants: list[dict], tokens: int) -> list[dict]:
    """GPU study of P99.9: dNLL of every variant over FP32."""
    return [result_row(config, method_label("group128_quant_int4", r["variant"].replace(".", "").replace("*", "").lower()),
                       "Qwen3-1.7B-Base/WikiText-2 GPU/P99.9 study", tokens, "delta_nll", r["dnll"],
                       note=f'weight MSE {r["mse"]:.4g}; gap to P100 {r["gap_to_p100"]:.4g} '
                            f'[{r["gap_low"]:.4g}, {r["gap_high"]:.4g}]') for r in variants]


def source_rows(config: Config, harm: list[dict]) -> list[dict]:
    """GPU runs that apply only the clipping or only the rounding error."""
    return [result_row(config, source_label(r["method"], r["bits"], r["kind"]),
                       f'Qwen3-1.7B-Base/WikiText-2 GPU/error source/{r["run_id"]}', r["n"], "delta_ppl", r["delta_ppl"],
                       note=f'weight MSE {r["mse"]:.4g}; dNLL/token {r["dnll"]:.4g} [{r["dnll_low"]:.4g}, {r["dnll_high"]:.4g}]')
            for r in harm]


def main_table(config: Config, tables: dict[str, Any]) -> list[dict]:
    """All rows of ``ket_qua.csv``; ``tables`` holds the output of every experiment by name."""
    t = tables
    return [*fixture_rows(config, t["methods"]),
            *cost_rows(config, t["complexity"], t["dequant"], t["matmul"]),
            *tile_rows(config, t["tiles_methods"]),
            *balance_rows(config, t["sinq_reversal"]),
            *decode_share_rows(config, t["decode_share"]),
            *block_rows(config, "21 tiles", t["tiles_sweep"], t["tiles_minima"]),
            *block_rows(config, "21 blocks", t["blocks_sweep"], t["blocks_minima"]),
            *t["snapshots"],
            *threshold_rows(config, t["variants"], t["variant_tokens"]),
            *source_rows(config, t["harm"])]
