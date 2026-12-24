"""Single CPU entrypoint running all local A3 sweeps, benchmarks, and reporting."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.block_studies import k_rule
from src.blocks import run_blocks
from src.complexity import ComplexityBenchmark, dequant_benchmark, matmul_benchmark, replay_controls, replay_timing
from src.config import Config
from src.decompose import analyze_sources
from src.early_predictions import score_e1_e3
from src.holdout import posthoc_rule, run_timing, write_holdout
from src.io import aligned, save_table
from src.mechanism_analysis import mechanism_tables
from src.reporting import ResultReporter, method_label, result_row
from src.report_tables import write_report_tables
from src.sweep import fixture, run_a3
from src.uncertainty import coverage, plasmode_coverage
from src.week8_predictions import score_week8


BLOCK_METHODS = {"tensor": "minmax", "group": "group128_quant", "group_asym": "group128_asym"}
MATMUL_LABELS = {"float32": ("fp32_reference",), "float16_native": ("float16", "native"), "float16": ("float16",),
                 "bfloat16": ("bfloat16",), "int8_group": ("int8_group",), "int4_group": ("int4_group",),
                 "int4_group_blockwise": ("int4_group", "blockwise")}


def source_label(method: str, bits: int, kind: str) -> str:
    """``group128_p9975`` -> ``group128_quant/INT4/p9975_<kind>``; other decompose labels keep their method."""
    if method.startswith("group128_p"):
        return method_label(f"group128_quant_int{bits}", f'{method.removeprefix("group128_")}_{kind}')
    return method_label(f"{method}_int{bits}", kind)


def percentile_tag(percentile: float) -> str:
    """``0.9975`` -> ``p9975``, ``1.0`` -> ``p100`` (same tag as the decompose labels)."""
    return "p100" if percentile == 1.0 else "p" + repr(float(percentile)).removeprefix("0.")


def block_rows(config: Config, curves: list[dict], minima: list[dict]) -> list[dict]:
    """Main 21-block result: per-tensor MSE minimum, plus the median over tensors at every sweep point."""
    rows = [result_row(config, method_label(f'{BLOCK_METHODS[r["granularity"]]}_int{r["bits"]}'),
                       f'Qwen3-1.7B-Base/21 blocks/minimum/{r["tensor"]}', r["n"], "weight_mse", r["mse_total"],
                       note=f'{r["granularity"]}; best percentile {r["percentile"]}; clip MSE {r["mse_clip"]:.4g}; '
                            f'round MSE {r["mse_round"]:.4g}')
            for r in minima]
    keys = sorted({(r["granularity"], r["bits"], r["percentile"]) for r in curves})
    for granularity, bits, percentile in keys:
        point = [r for r in curves if (r["granularity"], r["bits"], r["percentile"]) == (granularity, bits, percentile)]
        rows.append(result_row(config, method_label(f"{BLOCK_METHODS[granularity]}_int{bits}", percentile_tag(percentile)),
                               "Qwen3-1.7B-Base/21 blocks/median over tensors", sum(r["n"] for r in point),
                               "weight_mse", float(np.median([r["mse_total"] for r in point])),
                               note=f"{granularity}; percentile {percentile}; median over {len(point)} tensors; "
                                    "kich_co = total weights"))
    return rows


def coverage_rows(config: Config) -> list[dict]:
    """Gaussian coverage check plus the plasmode check on real per-document NLL differences."""
    from src.io import read_json, verify_inventory

    analysis = config["analysis"]
    folder = config.path("snapshots") / analysis["coverage_snapshot"]
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    evaluation = read_json(folder / "matrix.json")["evaluation"]
    first, second = (evaluation[name]["doc_stats"] for name in analysis["coverage_pair"])
    differences = [b["nll"] - a["nll"] for a, b in zip(first, second, strict=True)]
    tokens = [a["tokens"] for a in first]
    return [*coverage(analysis), *plasmode_coverage(analysis, differences, tokens)]


def gpu_runs(config: Config) -> list[dict]:
    """GPU-function seconds and hardware of every verified snapshot, so report timings are traceable."""
    from src.io import read_json, verify_inventory

    rows = []
    for manifest in sorted(config.path("snapshots").rglob("*manifest.json")):
        verify_inventory(manifest.parent, read_json(manifest)["files"])
        for name in read_json(manifest)["files"]:
            if not name.endswith(".json"):  # CSVs of the saved CPU timing run
                continue
            run = read_json(manifest.parent / name)
            seconds = run.get("gpu_function_seconds", run.get("elapsed_gpu_function_s"))
            if seconds is not None:
                rows.append(dict(snapshot=(manifest.parent / name).relative_to(config.path("snapshots")).as_posix(),
                                 run_id=run.get("run_id", ""), pilot=run.get("pilot", ""), gpu=run.get("gpu", ""),
                                 gpu_function_seconds=seconds))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    config = Config.load(parser.parse_args().config)
    folder = config.path("results")

    start = perf_counter()

    def phase(label: str) -> None:
        print(f"[{perf_counter() - start:7.1f} s] {label}", flush=True)

    reporter = ResultReporter(config)
    methods = run_a3(config)
    phase("A3 sweeps, reversal and controlled studies")
    block_tables = run_blocks(config)
    phase("21-tensor block sweep, bounds and block studies")
    holdout = write_holdout(config)
    phase("held-out blocks: predictions E4-E17 (CPU, GPU replay)")
    posthoc, posthoc_summary = posthoc_rule(config)
    save_table(folder / "a3" / "posthoc_rule.csv", posthoc)
    save_table(folder / "a3" / "posthoc_rule_summary.csv", posthoc_summary)
    phase("post-hoc off-centre rule: fit on 42 blocks, test on unseen layers")
    complexity = ComplexityBenchmark(config).run()
    phase("complexity benchmark")
    save_table(folder / "tv3" / "coverage.csv", aligned(coverage_rows(config)))
    phase("CI coverage (Gaussian and plasmode)")
    dequant, _ = dequant_benchmark(config)
    matmul = matmul_benchmark(config)
    reporter.write_figures(folder / "tv3")
    phase("dequantization benchmark and figures")
    timing = run_timing(config)
    for name, rows in timing.items():
        save_table(folder / "tv3" / f"{name}.csv", rows)
    replay_timing(config, folder)
    replay_controls(config, folder)
    phase("timing predictions E11, E12; replay of the saved timing run")

    bits = config["quantization"]["bits"][0]
    e12_shape = "x".join(map(str, config["holdout"]["e12"]["shape"]))
    main_rows = [
        result_row(config, method_label(f'{r["method"]}_int{r["bits"]}'), f'Qwen3-1.7B-Base/k_proj fixture/{r["case"]}',
                   r["n"], "weight_mse", r["mse_total"], note=f'c={r["threshold"]}')
        for r in methods
    ]
    main_rows.extend(
        result_row(config, method_label(f'{r["method"]}_int{bits}'), f'CPU benchmark/{r["phase"]}', r["size"],
                   "none", thoi_gian_s=r["median_seconds"], bo_nho_byte=r["peak_rss_bytes"],
                   note="median runtime; peak RSS")
        for r in complexity
    )
    main_rows.extend(
        result_row(config, method_label(r["format"]), "CPU benchmark/dequantize to FP32", r["size"], "none",
                   thoi_gian_s=r["median_seconds"], bo_nho_byte=r["stored_bytes"],
                   note="median runtime; stored payload bytes")
        for r in dequant
    )
    main_rows.extend(
        result_row(config, method_label(*MATMUL_LABELS[r["format"]]),
                   f'CPU benchmark/matmul {r["out_features"]}x{r["in_features"]} @ {r["tokens"]} tokens',
                   r["out_features"] * r["in_features"], "none", thoi_gian_s=r["median_seconds"],
                   bo_nho_byte=r["stored_bytes"], note=f'decode + W @ X; relative output error {r["relative_output_error"]:.3g}')
        for r in matmul
    )
    main_rows.extend(
        result_row(config, method_label(f'{name}_int{r["bits"]}'), f'Qwen3-1.7B-Base/held-out block/{r["tensor"]}',
                   r["n"],
                   "weight_mse", r[f"mse_{name}"], note=f'E4; table choice {r["table_choice"]}')
        for r in holdout["e4_decision"] for name in ("minmax", "aciq_laplace", "group128_asym", "group128_quant")
    )
    main_rows.extend(
        result_row(config, method_label(f'{name}_int{r["bits"]}'), f'Qwen3-1.7B-Base/post-hoc test block/{r["tensor"]}',
                   r["n"], "weight_mse", r[f"mse_{name}"],
                   note=f'POST-HOC rule choice {r["posthoc_choice"]}')
        for r in posthoc if r["role"] == "test" for name in ("minmax", "aciq_laplace", "group128_asym", "group128_quant")
    )
    main_rows.extend(
        result_row(config, method_label("group128_quant_int4", f'decode_t{r["tokens"]}_r{r["round"]}'),
                   f'CPU benchmark/E12 decode + matmul {e12_shape} @ {r["tokens"]} tokens, round {r["round"]}', r["tokens"], "none",
                   thoi_gian_s=r["decode_seconds"] + r["matmul_seconds"],
                   note=f'E12 decode + W @ X; relative output error {r["relative_error"]:.3g}')
        for r in timing["e12_decode_share"]
    )
    main_rows.extend(block_rows(config, block_tables["blocks_sweep"], block_tables["blocks_minima"]))
    main_rows.extend(reporter.collect_archived())
    main_rows.extend(reporter.collect_matrix())
    main_rows.extend(reporter.collect_group_asym())
    harm, contrasts = analyze_sources(config)
    save_table(folder / "a3" / "source_harm.csv", harm)
    save_table(folder / "a3" / "source_contrasts.csv", contrasts)
    save_table(folder / "a3" / "e1_e3_verdicts.csv", score_e1_e3(folder))
    week8, lambda_rows = score_week8(config, fixture(config), folder)
    save_table(folder / "a3" / "week8_verdicts.csv", week8)
    save_table(folder / "a3" / "week8_lambda.csv", lambda_rows)
    mechanism = mechanism_tables(config)
    for name, rows in mechanism.items():
        save_table(folder / "a3" / f"{name}.csv", rows)
    main_rows.extend(
        result_row(config, method_label("group128_quant_int4", r["variant"].replace(".", "").replace("*", "").lower()),
                   "Qwen3-1.7B-Base/WikiText-2 GPU/P99.9 study", 298876, "delta_nll", r["dnll"],
                   note=f'weight MSE {r["mse"]:.4g}; gap to P100 {r["gap_to_p100"]:.4g} [{r["gap_low"]:.4g}, {r["gap_high"]:.4g}]')
        for r in mechanism["mechanism_variants"]
    )
    save_table(folder / "a3" / "k_rule.csv", list(k_rule(config, block_tables["blocks_curves"], contrasts)))
    main_rows.extend(
        result_row(config, source_label(r["method"], r["bits"], r["kind"]),
                   f'Qwen3-1.7B-Base/WikiText-2 GPU/error source/{r["run_id"]}', r["n"], "delta_ppl", r["delta_ppl"],
                   note=f'weight MSE {r["mse"]:.4g}; dNLL/token {r["dnll"]:.4g} [{r["dnll_low"]:.4g}, {r["dnll_high"]:.4g}]')
        for r in harm
    )
    save_table(folder / "ket_qua.csv", main_rows)
    save_table(folder / "gpu_runs.csv", gpu_runs(config))
    write_report_tables(folder)
    phase("snapshot replay, ket_qua.csv and report tables")


if __name__ == "__main__":
    main()
