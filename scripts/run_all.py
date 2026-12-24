"""Single CPU entrypoint: run every experiment in order, then write ``results/``.

This file only fixes the order. Experiments live in ``src/`` (map in README.md); the rows of ``ket_qua.csv`` are built
by ``src/result_rows.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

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
from src.mechanism_analysis import load_snapshot, mechanism_tables, scored_tokens
from src.report_tables import write_report_tables
from src.reporting import ResultReporter, coverage_rows, gpu_runs
from src.result_rows import main_table
from src.sweep import fixture, run_a3
from src.week8_predictions import score_week8


def weight_studies(config: Config, phase) -> dict:
    """Deterministic CPU studies on real and synthetic weights."""
    tables = {"methods": run_a3(config)}
    phase("A3 sweeps, reversal and controlled studies")
    tables.update(run_blocks(config))
    phase("21-tensor block sweep, bounds and block studies")
    tables["held_out"] = write_holdout(config)["e4_decision"]
    phase("held-out blocks: predictions E4-E17 (CPU, GPU replay)")
    tables["posthoc"], summary = posthoc_rule(config)
    save_table(config.path("results") / "a3/posthoc_rule.csv", tables["posthoc"])
    save_table(config.path("results") / "a3/posthoc_rule_summary.csv", summary)
    phase("post-hoc off-centre rule: fit on 42 blocks, test on unseen layers")
    return tables


def cost_studies(config: Config, reporter: ResultReporter, phase) -> dict:
    """Time and memory benchmarks, CI coverage, and the replay of the timing runs quoted in the report."""
    folder = config.path("results") / "tv3"
    tables = {"complexity": ComplexityBenchmark(config).run()}
    phase("complexity benchmark")
    save_table(folder / "coverage.csv", aligned(coverage_rows(config)))
    phase("CI coverage (Gaussian and plasmode)")
    tables["dequant"], _ = dequant_benchmark(config)
    tables["matmul"] = matmul_benchmark(config)
    reporter.write_figures(folder)
    phase("dequantization benchmark and figures")
    timing = run_timing(config)
    for name, rows in timing.items():
        save_table(folder / f"{name}.csv", rows)
    replay_timing(config, config.path("results"))
    replay_controls(config, config.path("results"))
    phase("timing predictions E11, E12; replay of the saved timing run")
    return {**tables, "decode_share": timing["e12_decode_share"]}


def saved_gpu_studies(config: Config, reporter: ResultReporter, curves: list[dict]) -> dict:
    """Tables of the verified GPU snapshots, and the verdicts of the predictions that need them."""
    results = config.path("results")
    folder = results / "a3"
    snapshots = [*reporter.collect_archived(), *reporter.collect_matrix(), *reporter.collect_group_asym()]
    harm, contrasts = analyze_sources(config)
    save_table(folder / "source_harm.csv", harm)
    save_table(folder / "source_contrasts.csv", contrasts)
    save_table(folder / "e1_e3_verdicts.csv", score_e1_e3(results))
    week8, lambda_rows = score_week8(config, fixture(config), results)
    save_table(folder / "week8_verdicts.csv", week8)
    save_table(folder / "week8_lambda.csv", lambda_rows)
    mechanism = mechanism_tables(config)
    for name, rows in mechanism.items():
        save_table(folder / f"{name}.csv", rows)
    save_table(folder / "k_rule.csv", list(k_rule(config, curves, contrasts)))
    save_table(results / "gpu_runs.csv", gpu_runs(config))
    return {"snapshots": snapshots, "harm": harm, "variants": mechanism["mechanism_variants"],
            "variant_tokens": scored_tokens(load_snapshot(config))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    config = Config.load(parser.parse_args().config)
    start = perf_counter()

    def phase(label: str) -> None:
        print(f"[{perf_counter() - start:7.1f} s] {label}", flush=True)

    reporter = ResultReporter(config)
    tables = weight_studies(config, phase)
    tables.update(cost_studies(config, reporter, phase))
    tables.update(saved_gpu_studies(config, reporter, tables["blocks_curves"]))
    save_table(config.path("results") / "ket_qua.csv", main_table(config, tables))
    write_report_tables(config.path("results"))
    phase("snapshot replay, ket_qua.csv and report tables")


if __name__ == "__main__":
    main()
