"""Tải mô hình và văn bản về ``data/assets`` rồi kiểm tra toàn vẹn (không cần để chạy ``run_all.py``).

    python scripts/download_assets.py                 # Qwen3-1.7B-Base và WikiText-2 test, khoảng 3,4 GB
    python scripts/download_assets.py --extra         # thêm SmolLM2-1.7B, WikiText-2 validation và C4, tổng khoảng 6,9 GB
    python scripts/download_assets.py --verify-only   # không tải, chỉ kiểm tệp đã có (thêm --extra để kiểm cả phần sau)

Mỗi tệp phải khớp số byte và SHA-256 ghi trong ``data/tai_ve.json``. Phần tải cần ``huggingface_hub`` (``requirements-gpu.txt``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import Config  # noqa: E402
from src.core.io import read_json, sha256_file  # noqa: E402

CHECKSUMS = ROOT / "data" / "tai_ve.json"


def verify(files: list[dict], assets: Path) -> list[str]:
    """Danh sách lỗi của ``files`` trong ``assets``: thiếu tệp, sai số byte hoặc sai SHA-256; rỗng là mọi tệp đều đúng."""
    errors = []
    for item in files:
        path = assets / item["path"]
        if not path.is_file():
            errors.append(f"{item['path']}: missing")
        elif path.stat().st_size != item["bytes"]:
            errors.append(f"{item['path']}: {path.stat().st_size} bytes, expected {item['bytes']}")
        elif sha256_file(path) != item["sha256"]:
            errors.append(f"{item['path']}: SHA-256 mismatch")
        else:
            print(f"OK {item['path']}  sha256={item['sha256']}")
    return errors


def main() -> None:
    """Tải (nếu cần) rồi kiểm tra; thoát với lỗi nếu có tệp sai."""
    parser = argparse.ArgumentParser(description="Download the models and texts, then check size and SHA-256.")
    parser.add_argument("--config", default=ROOT / "config.yaml", type=Path)
    parser.add_argument("--extra", action="store_true", help="also SmolLM2-1.7B, WikiText-2 validation and C4")
    parser.add_argument("--verify-only", action="store_true", help="check the files already on disk")
    args = parser.parse_args()
    config = Config.load(args.config)
    assets = config.path("assets")
    if not args.verify_only:
        from src.gpu.checkpoint import prepare_assets
        from src.gpu.texts import prepare_extra

        prepare_assets(config, assets)
        if args.extra:
            prepare_extra(config, assets)
    parts = {"main", "extra"} if args.extra else {"main"}
    errors = verify([f for f in read_json(CHECKSUMS)["files"] if f["part"] in parts], assets)
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
