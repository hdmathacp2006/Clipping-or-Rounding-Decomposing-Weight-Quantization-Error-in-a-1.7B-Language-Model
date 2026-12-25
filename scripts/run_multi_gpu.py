"""Chạy ma trận PPL trên mọi GPU của máy này (Kaggle T4 x2) và lưu cùng định dạng với lượt Modal.

    python scripts/run_multi_gpu.py --run-id kaggle-1 --stage pilot   # 4 cửa sổ, để thử
    python scripts/run_multi_gpu.py --run-id kaggle-1 --stage full    # toàn bộ WikiText-2 test

Cần ``data/assets`` (``scripts/download_assets.py``) và khoảng 9 GB đĩa tạm. Cách chia việc: ``src/gpu/multi_gpu.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import Config, compute_fingerprint  # noqa: E402
from src.core.io import read_json, sha256_file, write_json  # noqa: E402
from src.gpu.multi_gpu import run  # noqa: E402
from src.quant.strategies import STRATEGY_NAMES  # noqa: E402


def main() -> None:
    """Đọc tham số, chạy, rồi ghi ``matrix.json`` và ``manifest.json``."""
    import torch

    parser = argparse.ArgumentParser(description="PPL matrix on every local GPU.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--stage", choices=("pilot", "full"), default="full")
    parser.add_argument("--batch-size", type=int, default=32, help="cửa sổ 256 token mỗi lô; 32 vừa với T4 16 GB")
    args = parser.parse_args()
    config = Config.load(ROOT / "config.yaml")
    config.data["evaluation"]["batch_size"] = args.batch_size
    config = Config(config.root, config.data, compute_fingerprint(config.data))
    devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    if not devices:
        raise SystemExit("No CUDA device found")
    source = hashlib.sha256()
    for path in sorted((ROOT / "src").rglob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    pilot, start = args.stage == "pilot", perf_counter()
    with tempfile.TemporaryDirectory() as work:
        result = run(config, config.path("assets"), Path(work), pilot, devices)
    wall = perf_counter() - start
    folder = config.path("snapshots") / "matrix" / args.run_id / args.stage
    path = write_json(folder / "matrix.json", dict(
        run_id=args.run_id, pilot=pilot, config_fingerprint=config.fingerprint, config=config.data, source_sha256=source.hexdigest(),
        launcher_sha256=sha256_file(__file__), assets=read_json(config.path("assets") / "manifest.json"),
        strategy_names=list(STRATEGY_NAMES), gpu=torch.cuda.get_device_name(), gpu_count=len(devices), cuda=torch.version.cuda,
        packages={name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "safetensors")},
        wall_seconds=wall, gpu_function_seconds=wall * len(devices), **result))
    write_json(folder / "manifest.json", {"files": {path.name: sha256_file(path)}})
    reference = result["evaluation"]["fp32_reference"]
    for name, score in sorted(result["evaluation"].items(), key=lambda item: item[1]["ppl"]):
        print(f"{name:<20} PPL {score['ppl']:.4f}")
    print(f"{len(devices)} GPU, {wall / 60:.1f} phút; hai GPU lệch tối đa {reference['cross_gpu_max_window_nll_per_token_delta']:.1e} "
          f"NLL/token trên {reference['cross_gpu_windows']} cửa sổ chung")


if __name__ == "__main__":
    main()
