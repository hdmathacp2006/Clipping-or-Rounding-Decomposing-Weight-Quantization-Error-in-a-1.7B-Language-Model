"""Đóng gói ``01_A3.zip`` để nộp, bỏ môi trường ảo và cache.

Trước khi nén, mọi bản lưu trong ``data/saved_runs`` được băm lại và ``pytest -q`` phải qua, nên không thể nộp nhầm một bản lưu đã
bị đổi ký tự xuống dòng.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.io import verify_inventory  # noqa: E402

ARCHIVE_ROOT = "doan-A3-01"
ARCHIVE_NAME = "01_A3.zip"  # MaNhom_MaDeTai.zip, theo mục 3.1 của đề
EXCLUDED_DIRS = {".venv", "__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".claude"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp", ".part", ".zip", ".log"}
# ghi chú nội bộ và tệp nháp, không thuộc cấu trúc ở mục 4
EXCLUDED_FILES = {"danh_gia_do_an.md", "danh_gia_lai_do_an.md", "BAN_GIAO_PHIEN.md", "phieu_goi_y_du_doan.md",
                  "tong_quat.md", "tong_quat.pdf", "VIEC_CAN_SUA_DIEM_10.md"}
# phần dự đoán E4–E17: thiếu tệp nào thì không đóng gói
REQUIRED = ("data/blocks_holdout/blocks_bf16.npy", "data/blocks_holdout/parent.json", "data/blocks_holdout/LICENSE",
            "data/tiles/blocks_bf16.npy", "data/tiles_holdout/blocks_bf16.npy",
            "data/lich_su/phan_quyet_cu.csv", "data/tai_ve.json", "scripts/download_assets.py", "scripts/run_multi_gpu.py", "src/quant/tv3_sinq.py", "src/reporting/latex.py", "src/experiments/holdout.py", "src/gpu/gpu_holdout.py", "src/pipeline/registry.py",
            "src/predictions/limits.py", "src/predictions/deployment.py", "src/predictions/four_methods.py", "tests/test_holdout.py", "tests/test_injected_errors.py",
            "report/du_doan.md", "report/du_doan_bo_sung.md", "report/du_doan_E4_E17.md", "report/giao_thuc_P999.md", "report/du_doan_sinq.md", "report/du_doan_han_che.md", "report/du_doan_kernel_do_nhay.md", "report/du_doan_bon_phuong_an.md", "report/su_dung_ai.md", "report/bao_cao.tex", "report/Nhom01_BaoCao.pdf", "report/nguon_so.csv", "report/phan_cong.md", "scripts/run_all.py", "config.yaml", "results/ket_qua.csv")


def verify_snapshots(root: Path) -> int:
    """Băm lại mọi tệp có trong các bản kê; trả số tệp đã kiểm."""
    checked = 0
    for manifest in sorted((root / "data/saved_runs").rglob("*manifest.json")):
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        verify_inventory(manifest.parent, files)
        checked += len(files)
    return checked


def build_archive(root: Path, output_zip: Path) -> tuple[int, int]:
    """Tạo tệp ZIP giống hệt giữa hai lần chạy; trả ``(số tệp, số byte)``."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        path for path in sorted(root.rglob("*"))
        if path.is_file()
        and not (EXCLUDED_DIRS & set(path.relative_to(root).parts))
        and path.relative_to(root).parts[:2] not in {("data", "assets"), ("data", "runs")}
        and path.suffix not in EXCLUDED_SUFFIXES
        and path.relative_to(root).as_posix() not in EXCLUDED_FILES
        and path.resolve() != output_zip.resolve()
    ]
    missing = sorted(set(REQUIRED) - {path.relative_to(root).as_posix() for path in paths})
    if missing:
        raise FileNotFoundError(f"Submission is missing required files: {missing}")
    with NamedTemporaryFile(dir=output_zip.parent, suffix=".tmp", delete=False) as pending:
        temporary = Path(pending.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                member = zipfile.ZipInfo(f"{ARCHIVE_ROOT}/{path.relative_to(root).as_posix()}")
                archive.writestr(member, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        size = temporary.stat().st_size
        if size > 100 * 1024**2:
            raise ValueError(f"Submission archive exceeds 100 MiB ({size / 1024**2:.2f} MiB)")
        temporary.replace(output_zip)
    finally:
        temporary.unlink(missing_ok=True)
    return len(paths), size


def main() -> None:
    """Kiểm bản lưu, chạy kiểm thử, rồi nén ra cạnh thư mục repo."""
    parser = argparse.ArgumentParser(description="Package clean A3 submission zip (<= 100 MB).")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT.parent / ARCHIVE_NAME,
        help="Destination zip file path.",
    )
    args = parser.parse_args()
    print(f"Verified {verify_snapshots(ROOT)} snapshot files against their SHA-256 manifests")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)
    count, size_bytes = build_archive(ROOT, args.output.resolve())
    size_mb = size_bytes / (1024 * 1024)
    print(f"Created {args.output.resolve()} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
