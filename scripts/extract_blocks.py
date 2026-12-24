"""One-time extraction of a weight set (``blocks*`` or ``tiles*`` in ``config.yaml``) from the pinned Qwen checkpoint.

    python scripts/extract_blocks.py                        # rows around max|w|
    python scripts/extract_blocks.py --set blocks_holdout   # held-out set: middle rows
    python scripts/extract_blocks.py --set tiles            # full-height N x 128 column tiles

Without a local checkpoint: ``modal run scripts/run_modal.py::tiles`` cuts the tile sets on a CPU container.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.blocks import extract_set  # noqa: E402
from src.config import Config  # noqa: E402


def main() -> None:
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
