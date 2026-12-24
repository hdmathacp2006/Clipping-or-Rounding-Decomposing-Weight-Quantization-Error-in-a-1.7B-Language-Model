"""Measure every CPU timing study the report quotes and save it as a new SHA-256-checked timing run.

    python scripts/save_timing_run.py --config config.yaml

Run it alone on an idle machine (other load makes the timings noisy). It writes
data/saved_runs/timing/<run-id>/ in the layout replay_timing() verifies, then prints the run-id;
set ``analysis.timing_snapshot: timing/<run-id>`` in config.yaml and rerun run_all.py to quote it.

``--controls`` measures the memory-copy control next to the quantizer slopes, and the INT4 decode cost (a few minutes), quoted
through ``analysis.controls_snapshot``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.complexity import (  # noqa: E402
    ComplexityBenchmark, copy_control, decode_cost, dequant_benchmark, matmul_benchmark)  # noqa: E402
from src.config import Config  # noqa: E402
from src.holdout import run_timing  # noqa: E402
from src.io import save_table, sha256_file  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-id", default=f"timing-{datetime.now():%Y%m%d-%H%M%S}")
    parser.add_argument("--controls", action="store_true", help="only the memory-copy control and INT4 decode cost")
    args = parser.parse_args()
    config = Config.load(args.config)
    analysis = config["analysis"]
    folder = config.path("snapshots") / "timing" / args.run_id
    folder.mkdir(parents=True, exist_ok=False)  # never overwrite a saved run

    if args.controls:
        # The quantizer slopes are measured again here, so control and slopes come from one machine and one session.
        ComplexityBenchmark(config).run(analysis["complexity_sizes"] + analysis["complexity_sizes_large"], folder / "same_machine")
        tables = {**copy_control(config), "decode_cost": decode_cost(config)}
    else:
        ComplexityBenchmark(config).run(folder=folder)
        ComplexityBenchmark(config).run(analysis["complexity_sizes"] + analysis["complexity_sizes_large"], folder / "large")
        dequant, dequant_slopes = dequant_benchmark(config)
        tables = {"dequant_cost": dequant, "dequant_slopes": dequant_slopes, "matmul_cost": matmul_benchmark(config),
                  **run_timing(config)}
    for name, rows in tables.items():
        save_table(folder / f"{name}.csv", rows)

    files = {path.relative_to(folder).as_posix(): sha256_file(path)
             for path in sorted(folder.rglob("*.csv"))}
    (folder / "manifest.json").write_text(json.dumps({"files": files}, indent=2) + "\n", encoding="utf-8")
    print(args.run_id)


if __name__ == "__main__":
    main()
