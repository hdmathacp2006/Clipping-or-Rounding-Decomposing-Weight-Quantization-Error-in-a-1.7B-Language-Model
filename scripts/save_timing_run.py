"""Đo mọi thời gian CPU mà báo cáo trích và lưu thành một lượt mới có SHA-256.

    python scripts/save_timing_run.py --config config.yaml

Chạy một mình khi máy rảnh. Lượt mới nằm ở ``data/saved_runs/timing/<run-id>/``; muốn báo cáo dùng nó thì đặt
``analysis.timing_snapshot: timing/<run-id>`` trong ``config.yaml`` rồi chạy lại ``run_all.py``.

``--controls`` chỉ đo đối chứng chép bộ nhớ và chi phí giải lượng tử INT4 (vài phút), trích qua ``analysis.controls_snapshot``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import Config  # noqa: E402
from src.core.io import save_table, sha256_file  # noqa: E402
from src.experiments.cache_timing import run_timing  # noqa: E402
from src.experiments.complexity import ComplexityBenchmark  # noqa: E402
from src.experiments.copy_control import copy_control  # noqa: E402
from src.experiments.decode_cost import decode_cost, dequant_benchmark, matmul_benchmark  # noqa: E402


def main() -> None:
    """Đo, lưu các bảng và ghi bản kê."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-id", default=f"timing-{datetime.now():%Y%m%d-%H%M%S}")
    parser.add_argument("--controls", action="store_true", help="only the memory-copy control and INT4 decode cost")
    args = parser.parse_args()
    config = Config.load(args.config)
    analysis = config["analysis"]
    folder = config.path("snapshots") / "timing" / args.run_id
    folder.mkdir(parents=True, exist_ok=False)  # không bao giờ ghi đè lượt đã lưu

    if args.controls:
        # Đo lại độ dốc ngay tại đây, để đối chứng và độ dốc cùng một máy, một phiên.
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
