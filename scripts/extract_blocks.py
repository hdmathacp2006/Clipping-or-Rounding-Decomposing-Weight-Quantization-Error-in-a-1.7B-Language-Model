"""Cắt một bộ trọng số (``blocks*`` hoặc ``tiles*`` trong ``config.yaml``) ra khỏi checkpoint Qwen. Chỉ cần chạy một lần.

    python scripts/extract_blocks.py                        # các hàng quanh max|w|
    python scripts/extract_blocks.py --set blocks_holdout   # bộ giữ lại: các hàng ở giữa
    python scripts/extract_blocks.py --set tiles            # mảnh N x 128 đủ mọi hàng

Không có checkpoint trên máy thì dùng ``modal run scripts/run_modal.py::tiles`` (chỉ cần CPU).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiments.block_data import extract_set  # noqa: E402
from src.core.config import Config  # noqa: E402


def main() -> None:
    """Đọc tên bộ trọng số rồi cắt."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="data/assets/model/model.safetensors")
    parser.add_argument("--set", default="blocks", help="config section and paths key of the set")
    args = parser.parse_args()
    config = Config.load(ROOT / "config.yaml")
    folder = config.path(args.set)
    tensors = extract_set(config, args.set, ROOT / args.checkpoint, folder)
    print(folder, len(tensors), sum(t["size"] for t in tensors))


if __name__ == "__main__":
    main()
