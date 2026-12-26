"""Các dòng của ``results/ket_qua.csv``: mỗi hàm đổi kết quả của một thí nghiệm thành dòng 7 cột.

Phụ trách: TV1.
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.quant.strategies import STRATEGY_NAMES
from src.reporting.labels import method_label, result_row


BLOCK_METHODS = {"tensor": "minmax", "group": "group128_quant", "group_asym": "group128_asym", "sinq": "sinq128"}
MATMUL_LABELS = {"float32": ("fp32_reference",), "float16_native": ("float16", "native"), "float16": ("float16",),
                 "bfloat16": ("bfloat16",), "int8_group": ("int8_group",), "int4_group": ("int4_group",),
                 "int4_group_blockwise": ("int4_group", "blockwise")}


def source_label(method: str, bits: int, kind: str) -> str:
    """``group128_p9975`` → ``group128_quant/INT4/p9975_<loại>``, ``sinq64`` → ``sinq128/INT4/g64_<loại>``.

    Phương án giữ tên đã đăng ký (nên biết ai phụ trách), ngưỡng hoặc cỡ nhóm chuyển vào phần biến thể.
    """
    size_64 = {"group64_asym": "group128_asym", "sinq64": "sinq128"}
    if method in size_64:
        return method_label(f"{size_64[method]}_int{bits}", f"g64_{kind}")
    base, _, percentile = method.partition("_p")
    if percentile:
        return method_label(f'{ {"group128": "group128_quant"}.get(base, base)}_int{bits}', f"p{percentile}_{kind}")
    return method_label(f"{method}_int{bits}", kind)


def percentile_tag(percentile: float) -> str:
    """``0.9975`` → ``p9975``, ``1.0`` → ``p100``."""
    return "p100" if percentile == 1.0 else "p" + repr(float(percentile)).removeprefix("0.")


def block_rows(config: Config, samples: str, curves: list[dict], minima: list[dict]) -> list[dict]:
    """Đường cong ngưỡng trên 21 mẫu thật: cực tiểu của từng tensor và trung vị ở mỗi điểm quét."""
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
    """MSE của ba phương án không có scale cột trên mẫu ``k_proj`` và bản có ngoại lai."""
    return [result_row(config, method_label(f'{r["method"]}_int{r["bits"]}'), f'Qwen3-1.7B-Base/k_proj fixture/{r["case"]}',
                       r["n"], "weight_mse", r["mse_total"], note=f'c={r["threshold"]}') for r in methods]


def complexity_rows(config: Config, summary: list[dict]) -> list[dict]:
    """Thời gian trung vị và đỉnh RSS của hai pha chọn tham số và lượng tử."""
    bits = config["quantization"]["bits"][0]
    return [result_row(config, method_label(f'{r["method"]}_int{bits}'), f'CPU benchmark/{r["phase"]}', r["size"], "none",
                       thoi_gian_s=r["median_seconds"], bo_nho_byte=r["peak_rss_bytes"], note="median runtime; peak RSS")
            for r in summary]


def decode_rows(config: Config, dequant: list[dict], matmul: list[dict]) -> list[dict]:
    """Thời gian giải lượng tử về FP32 và nhân ``W @ X`` theo định dạng lưu."""
    rows = [result_row(config, method_label(r["format"]), "CPU benchmark/dequantize to FP32", r["size"], "none",
                       thoi_gian_s=r["median_seconds"], bo_nho_byte=r["stored_bytes"],
                       note="median runtime; stored payload bytes") for r in dequant]
    return rows + [result_row(config, method_label(*MATMUL_LABELS[r["format"]]),
                              f'CPU benchmark/matmul {r["out_features"]}x{r["in_features"]} @ {r["tokens"]} tokens',
                              r["out_features"] * r["in_features"], "none", thoi_gian_s=r["median_seconds"],
                              bo_nho_byte=r["stored_bytes"],
                              note=f'decode + W @ X; relative output error {r["relative_output_error"]:.3g}') for r in matmul]


def tile_rows(config: Config, trace: list[dict]) -> list[dict]:
    """MSE ở P100 của bốn phương án trên mọi mảnh đủ hàng, cả hai bộ."""
    return [result_row(config, method_label(f'{name}_int{r["bits"]}'), f'Qwen3-1.7B-Base/{r["tile_set"]}/{r["tensor"]}',
                       r["n"], "weight_mse", r[f"mse_{name}"], note=f'P100; lowest MSE: {r["winners"]}')
            for r in trace for name in STRATEGY_NAMES]


def balance_rows(config: Config, summary: list[dict]) -> list[dict]:
    """Thí nghiệm nghịch của SINQ128: MSE INT4 trung bình trên các seed ghép cặp ở mỗi mức."""
    size = int(np.prod(config["a3"]["sinq_reversal"]["shape"]))
    bits = config["a3"]["decision_bits"]
    return [result_row(config, method_label(f"{name}_int{bits}"),
                       f'synthetic/{r["axis"]} ratio {r["column_ratio"]:g} amplitude {r["amplitude"]:g}', size, "weight_mse",
                       r["mean_mse_asym"] + (r["delta_mse"] if name == "sinq128" else 0.0),
                       note=f'mean of {r["seeds"]} seeds; SINQ128 - Asym {r["delta_mse"]:.4g} [{r["ci_low"]:.4g}, {r["ci_high"]:.4g}]')
            for r in summary for name in ("group128_asym", "sinq128")]


def decode_share_rows(config: Config, rounds: list[dict]) -> list[dict]:
    """E12: thời gian giải mã cộng nhân của từng vòng."""
    shape = "x".join(map(str, config["holdout"]["e12"]["shape"]))
    return [result_row(config, method_label("group128_quant_int4", f'decode_t{r["tokens"]}_r{r["round"]}'),
                       f'CPU benchmark/E12 decode + matmul {shape} @ {r["tokens"]} tokens, round {r["round"]}',
                       r["tokens"], "none", thoi_gian_s=r["decode_seconds"] + r["matmul_seconds"],
                       note=f'E12 decode + W @ X; relative output error {r["relative_error"]:.3g}') for r in rounds]


def threshold_rows(config: Config, variants: list[dict], tokens: int) -> list[dict]:
    """Nghiên cứu P99,9 trên GPU: ΔNLL của mọi biến thể so với FP32."""
    return [result_row(config, method_label("group128_quant_int4", r["variant"].replace(".", "").replace("*", "").lower()),
                       "Qwen3-1.7B-Base/WikiText-2 GPU/P99.9 study", tokens, "delta_nll", r["dnll"],
                       note=f'weight MSE {r["mse"]:.4g}; gap to P100 {r["gap_to_p100"]:.4g} '
                            f'[{r["gap_low"]:.4g}, {r["gap_high"]:.4g}]') for r in variants]


def limits_rows(config: Config, scores: list[dict], grids: list[dict]) -> list[dict]:
    """Ba thí nghiệm GPU về hạn chế: ΔNLL so với FP32 trên cùng văn bản, INT4.

    Biến thể ``sinq128@99.95`` thuộc phương án ``sinq128``; các đối chứng không mang tên phương án đều sửa từ SINQ128.
    """
    def label(variant: str) -> str:
        """Tên chuẩn cho cột ``phuong_an``."""
        method, _, percentile = variant.partition("@")
        known = method in STRATEGY_NAMES
        return method_label(f"{method if known else 'sinq128'}_int4", ("p" + percentile.replace(".", "") if percentile else "") if known else variant)

    rows = [result_row(config, label(r["variant"]), f'{r["where"]} GPU/{r["study"]}', r["tokens"], "delta_nll", r["dnll"],
                       note=f'weight MSE {r["mse"]:.4g}; [{r["dnll_low"]:.4g}, {r["dnll_high"]:.4g}]') for r in scores]
    return rows + [result_row(config, method_label(f'{r["method"]}_int4', r["grid"]), "Qwen3-1.7B-Base/WikiText-2 GPU/grids", r["tokens"],
                              "delta_nll", r["dnll"], note=f'weight MSE {r["mse"]:.4g}') for r in grids]


def four_method_rows(config: Config, tables: dict[str, list[dict]]) -> list[dict]:
    """Ngưỡng, nguồn sai số và tám lưới của cả bốn phương án, rồi các định dạng chạy thật; ΔNLL so với FP32."""
    place, tokens = "Qwen3-1.7B-Base/WikiText-2 GPU/four_methods", tables["format_quality"][0]["tokens"]
    label = lambda r, suffix: method_label(f'{r["method"]}_int{r["bits"]}', suffix)
    interval = lambda r, name: f'[{r[f"{name}_low"]:.4g}, {r[f"{name}_high"]:.4g}]'
    rows = [result_row(config, label(r, percentile_tag(r["percentile"])), f"{place}/threshold", tokens, "delta_nll", r["dnll"],
                       note=f'weight MSE {r["mse"]:.4g}; {interval(r, "dnll")}') for r in tables["four_thresholds"]]
    rows += [result_row(config, label(r, f"{percentile_tag(r['percentile'])}_{kind}_only"), f"{place}/source", tokens, "delta_nll", r[f"dnll_{kind}"],
                        note=f'weight MSE {r[f"mse_{kind}"]:.4g}; {interval(r, kind)}') for r in tables["four_sources"] for kind in ("clip", "round")]
    rows += [result_row(config, label(r, r["grid"]), f"{place}/grids", tokens, "delta_nll", r["dnll"], note=f'weight MSE {r["mse"]:.4g}')
             for r in tables["four_grids"] if r["bits"] == 8 or r["method"] == "minmax"]
    seconds = {r["model"]: r["median_seconds"] for r in tables["format_repeats"] if r["task"] == "prefill"}
    return rows + [result_row(config, method_label(f'group128_quant_{r["model"]}', "real"), "Qwen3-1.7B-Base/WikiText-2 GPU/formats",
                              r["tokens"], "delta_nll", r["dnll"], seconds[f'{r["model"]}_group128_quant'], r["held_bytes"],
                              f'codes kept on the GPU; {interval(r, "dnll")}; seconds per {config["evaluation"]["context"]}-token window')
                   for r in tables["format_quality"] if r["model"] in ("int8", "int4")]


def kernel_rows(config: Config, quality: list[dict], speed: list[dict]) -> list[dict]:
    """Ba phương án chạy bằng kernel INT4 thật trên GPU: ΔNLL so với FP32, thời gian đọc một cửa sổ, bộ nhớ giữ trên GPU."""
    seconds = {r["model"]: r["median_seconds"] for r in speed if r["task"] == "prefill"}
    window = config["evaluation"]["context"]
    return [result_row(config, method_label(f'{r["model"]}_int4', "kernel"), "Qwen3-1.7B-Base/WikiText-2 GPU/int4_kernel", r["tokens"],
                       "delta_nll", r["dnll"], seconds[r["model"]], r["held_bytes"],
                       f'packed INT4 kernel; [{r["dnll_low"]:.4g}, {r["dnll_high"]:.4g}]; seconds per {window}-token window; bytes held on the GPU')
            for r in quality if r["model"] != "bf16"]


def source_rows(config: Config, harm: list[dict]) -> list[dict]:
    """Các lượt GPU chỉ có sai số cắt hoặc chỉ có sai số làm tròn."""
    return [result_row(config, source_label(r["method"], r["bits"], r["kind"]),
                       f'Qwen3-1.7B-Base/WikiText-2 GPU/error source/{r["run_id"]}', r["n"], "delta_ppl", r["delta_ppl"],
                       note=f'weight MSE {r["mse"]:.4g}; dNLL/token {r["dnll"]:.4g} [{r["dnll_low"]:.4g}, {r["dnll_high"]:.4g}]')
            for r in harm]
