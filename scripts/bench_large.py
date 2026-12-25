"""Đo độ phức tạp cả ở N = 8 và 16 triệu; tách khỏi ``run_all.py`` vì tốn thời gian.

    python scripts/bench_large.py --config config.yaml

Ghi ``results/tv3/large/``: cùng các bảng của thí nghiệm ``complexity``, trên ``complexity_sizes`` và ``complexity_sizes_large``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiments.complexity import ComplexityBenchmark  # noqa: E402
from src.core.config import Config  # noqa: E402


def main() -> None:
    """Đọc ``--config`` rồi chạy phép đo."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    config = Config.load(parser.parse_args().config)
    analysis = config["analysis"]
    folder = config.path("results") / "tv3" / "large"
    ComplexityBenchmark(config).run(analysis["complexity_sizes"] + analysis["complexity_sizes_large"], folder)
    print(folder)


if __name__ == "__main__":
    main()
