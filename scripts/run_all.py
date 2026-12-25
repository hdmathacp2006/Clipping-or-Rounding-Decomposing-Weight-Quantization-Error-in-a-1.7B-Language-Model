"""Điểm vào duy nhất: chạy toàn bộ hoặc từng thí nghiệm CPU và ghi ``results/``.

    python scripts/run_all.py --config config.yaml                    # tất cả, từ đầu
    python scripts/run_all.py --config config.yaml --list             # xem danh sách
    python scripts/run_all.py --config config.yaml --only tiles       # một thí nghiệm
    python scripts/run_all.py --config config.yaml --only blocks,signal

Tệp này chỉ đọc tham số dòng lệnh. Danh sách thí nghiệm ở ``src/pipeline/registry.py``, cách chạy ở ``src/pipeline/runner.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import Config  # noqa: E402
from src.pipeline.runner import listing, run  # noqa: E402


def main() -> None:
    """Đọc tham số, rồi in danh sách hoặc chạy thí nghiệm."""
    parser = argparse.ArgumentParser(description="Chạy các thí nghiệm CPU của đồ án A3.")
    parser.add_argument("--config", required=True, type=Path, help="đường dẫn config.yaml")
    parser.add_argument("--only", default="", help="tên các thí nghiệm cần chạy, cách nhau bằng dấu phẩy")
    parser.add_argument("--list", action="store_true", help="in danh sách thí nghiệm rồi thoát")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # cửa sổ lệnh Windows có thể không dùng UTF-8
        stream.reconfigure(encoding="utf-8", errors="replace")
    if args.list:
        print(listing())
        return
    run(Config.load(args.config), [name.strip() for name in args.only.split(",") if name.strip()] or None)


if __name__ == "__main__":
    main()
