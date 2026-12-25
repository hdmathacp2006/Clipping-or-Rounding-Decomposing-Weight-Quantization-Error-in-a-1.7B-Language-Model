"""Giải lượng tử về FP32 và nhân ``W @ X`` tốn bao nhiêu với từng định dạng lưu?

Đầu vào: trọng số tổng hợp có seed. Đầu ra: ``results/tv3/dequant_cost.csv``, ``dequant_slopes.csv``, ``matmul_cost.csv``.
Phụ trách: TV4.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only decode``
"""
from __future__ import annotations

from time import perf_counter

import numpy as np

from src.core.config import Config
from src.core.io import save_table
from src.experiments.complexity import log_log_slope
from src.quant.ops_numpy import NUMPY_OPS
from src.quant.quantize import bfloat16_bits


def dequant_payloads(size: int, group_size: int, seed: int) -> dict[str, tuple]:
    """Dữ liệu lưu của mỗi định dạng và hàm khôi phục nó về FP32, cho ``size`` trọng số."""
    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.01, 0.1, size // group_size).astype(np.float32)
    int4 = NUMPY_OPS.pack_int4(rng.integers(-7, 8, size, dtype=np.int8))
    int8 = rng.integers(-127, 128, size, dtype=np.int8)
    fp32 = rng.normal(size=size).astype(np.float32)
    fp16 = fp32.astype(np.float16)
    bf16 = bfloat16_bits(fp32)
    return {
        "int4_group": (int4.nbytes + scales.nbytes, lambda: (
            NUMPY_OPS.unpack_int4(int4, (size,)).reshape(-1, group_size).astype(np.float32) * scales[:, None])),
        "int8_group": (int8.nbytes + scales.nbytes, lambda: (
            int8.reshape(-1, group_size).astype(np.float32) * scales[:, None])),
        "float16": (fp16.nbytes, lambda: fp16.astype(np.float32)),
        "bfloat16": (bf16.nbytes, lambda: (bf16.astype(np.uint32) << 16).view(np.float32)),
    }


def dequant_benchmark(config: Config) -> tuple[list[dict], list[dict]]:
    """Thời gian khôi phục theo N của mỗi định dạng, thông lượng và độ dốc log–log."""
    analysis = config["analysis"]
    group_size = config["quantization"]["group_size"]
    rows: list[dict] = []
    for size in analysis["complexity_sizes"]:
        for name, (stored, operation) in dequant_payloads(size, group_size, config["seed"]).items():
            times = []
            for _ in range(analysis["complexity_repeats"]):
                start = perf_counter()
                operation()
                times.append(perf_counter() - start)
            seconds = float(np.median(times))
            rows.append(dict(format=name, size=size, stored_bytes=stored, median_seconds=seconds,
                             ns_per_element=1e9 * seconds / size,
                             bytes_per_second=(stored + 4 * size) / seconds))
    slopes = []
    for name in dict.fromkeys(row["format"] for row in rows):
        subset = [row for row in rows if row["format"] == name]
        for minimum in (min(analysis["complexity_sizes"]), analysis["large_n_minimum"]):
            chosen = [row for row in subset if row["size"] >= minimum]
            slope, r2 = log_log_slope([r["size"] for r in chosen], [r["median_seconds"] for r in chosen])
            slopes.append(dict(format=name, minimum=minimum, slope=slope, r2=r2))
    folder = config.path("results") / "tv3"
    save_table(folder / "dequant_cost.csv", rows)
    save_table(folder / "dequant_slopes.csv", slopes)
    return rows, slopes


def decode_cost(config: Config) -> list[dict]:
    """Thời gian giải mã INT4 của Group128, Group128Asym và SINQ128, đo xen kẽ để máy nóng lên đều cho cả ba."""
    size, group = int(config["analysis"]["decode_size"]), config["quantization"]["group_size"]
    rng = np.random.default_rng(config["seed"])
    scales = rng.uniform(0.01, 0.1, size // group).astype(np.float32)
    signed = NUMPY_OPS.pack_int4(rng.integers(-7, 8, size, dtype=np.int8))
    zeros = rng.integers(0, 16, size // group, dtype=np.uint8)
    width = int(config["analysis"]["decode_columns"])  # SINQ128 thêm một scale FP32 cho mỗi cột
    columns = rng.uniform(1, 2, width).astype(np.float32)
    operations = {
        "group128_quant": (signed.nbytes + scales.nbytes, lambda: (
            NUMPY_OPS.unpack_int4(signed, (size,)).reshape(-1, group).astype(np.float32) * scales[:, None])),
        "group128_asym": (signed.nbytes + scales.nbytes + zeros.nbytes, lambda: (
            (NUMPY_OPS.unpack_int4(signed, (size,)).reshape(-1, group).astype(np.float32)
             - zeros.astype(np.float32)[:, None]) * scales[:, None])),
        "sinq128": (signed.nbytes + scales.nbytes + zeros.nbytes + columns.nbytes, lambda: (
            ((NUMPY_OPS.unpack_int4(signed, (size,)).reshape(-1, group).astype(np.float32)
              - zeros.astype(np.float32)[:, None]) * scales[:, None]).reshape(-1, width) * columns))}
    times = {name: [] for name in operations}
    for repeat in range(int(config["analysis"]["decode_repeats"]) + 1):
        for name, (_, operation) in operations.items():
            start = perf_counter()
            operation()
            if repeat:
                times[name].append(perf_counter() - start)
    base = np.array(times["group128_quant"])
    boot = np.random.default_rng(config["analysis"]["bootstrap_seed"]).integers(
        base.size, size=(config["analysis"]["bootstrap_samples"], base.size))
    rows = []
    for name, (stored, _) in operations.items():
        t = np.array(times[name])
        ratios = np.median(t[boot], axis=1) / np.median(base[boot], axis=1)  # cùng lần lặp được bốc cho cả hai định dạng
        rows.append(dict(method=name, size=size, bits_per_weight=8 * stored / size, repeats=t.size,
                         median_seconds=float(np.median(t)), time_over_symmetric=float(np.median(t) / np.median(base)),
                         ratio_low=float(np.quantile(ratios, 0.025)), ratio_high=float(np.quantile(ratios, 0.975))))
    return rows


def matmul_payloads(out_features: int, in_features: int, group_size: int, seed: int,
                    weight_scale: float, block_elements: int) -> dict[str, tuple]:
    """Trọng số lưu của một phép chiếu theo từng định dạng và hàm tính ``W @ X`` từ nó."""
    rng = np.random.default_rng(seed)
    size = out_features * in_features
    weight = (rng.standard_normal(size) * weight_scale).astype(np.float32)
    scales = (np.abs(weight).reshape(-1, group_size).max(axis=1) / 7).astype(np.float32)
    int4 = NUMPY_OPS.pack_int4(np.clip(np.rint(weight.reshape(-1, group_size) / scales[:, None]), -7, 7).astype(np.int8))
    scales8 = (np.abs(weight).reshape(-1, group_size).max(axis=1) / 127).astype(np.float32)
    int8 = np.rint(weight.reshape(-1, group_size) / scales8[:, None]).astype(np.int8)
    fp16 = weight.astype(np.float16)
    bf16 = bfloat16_bits(weight)
    shape = (out_features, in_features)
    rows_per_block = max(1, block_elements // in_features)

    def int4_blockwise(x: np.ndarray) -> np.ndarray:
        """Nhân từng khối hàng, chỉ giải mã khối đang dùng để không tốn RAM."""
        out = np.empty((out_features, x.shape[1]), dtype=np.float32)
        per_row = in_features // group_size
        for start in range(0, out_features, rows_per_block):
            stop = min(start + rows_per_block, out_features)
            codes = NUMPY_OPS.unpack_int4(int4[start * in_features // 2: stop * in_features // 2],
                                          ((stop - start) * in_features,))
            block = (codes.reshape(-1, group_size).astype(np.float32)
                     * scales[start * per_row: stop * per_row, None]).reshape(stop - start, in_features)
            out[start:stop] = block @ x
        return out

    return {
        "float32": (weight.nbytes, lambda x: weight.reshape(shape) @ x),
        "float16_native": (fp16.nbytes, lambda x: fp16.reshape(shape) @ x.astype(np.float16)),
        "float16": (fp16.nbytes, lambda x: fp16.astype(np.float32).reshape(shape) @ x),
        "bfloat16": (bf16.nbytes, lambda x: (bf16.astype(np.uint32) << 16).view(np.float32).reshape(shape) @ x),
        "int8_group": (int8.nbytes + scales8.nbytes,
                       lambda x: (int8.astype(np.float32) * scales8[:, None]).reshape(shape) @ x),
        "int4_group": (int4.nbytes + scales.nbytes, lambda x: (
            NUMPY_OPS.unpack_int4(int4, (size,)).reshape(-1, group_size).astype(np.float32) * scales[:, None]
        ).reshape(shape) @ x),
        "int4_group_blockwise": (int4.nbytes + scales.nbytes, int4_blockwise),
    }


def matmul_benchmark(config: Config) -> list[dict]:
    """Thời gian ``W @ X`` của mỗi định dạng, tính cả giải mã."""
    analysis = config["analysis"]
    group_size = config["quantization"]["group_size"]
    rows = []
    for out_features, in_features in analysis["matmul_shapes"]:
        x = np.random.default_rng(analysis["matmul_x_seed"]).standard_normal(
            (in_features, analysis["matmul_tokens"])).astype(np.float32)
        payloads = matmul_payloads(out_features, in_features, group_size, config["seed"],
                                   analysis["matmul_weight_scale"], analysis["matmul_block_elements"])
        reference = payloads["float32"][1](x)
        for name, (stored, operation) in payloads.items():
            operation(x)  # làm nóng
            times = []
            for _ in range(analysis["complexity_repeats"]):
                start = perf_counter()
                result = operation(x)
                times.append(perf_counter() - start)
            error = float(np.linalg.norm(result.astype(np.float64) - reference) / np.linalg.norm(reference))
            rows.append(dict(format=name, out_features=out_features, in_features=in_features,
                             tokens=analysis["matmul_tokens"], stored_bytes=stored,
                             median_seconds=float(np.median(times)), relative_output_error=error))
    for row in rows:
        base = next(r for r in rows if (r["format"], r["out_features"], r["in_features"]) ==
                    ("float32", row["out_features"], row["in_features"]))
        row["time_over_float32"] = row["median_seconds"] / base["median_seconds"]
    save_table(config.path("results") / "tv3" / "matmul_cost.csv", rows)
    return rows


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi ``dequant_cost.csv``, ``dequant_slopes.csv`` và ``matmul_cost.csv`` vào ``results/tv3``."""
    return {"dequant": dequant_benchmark(config)[0], "matmul": matmul_benchmark(config)}
