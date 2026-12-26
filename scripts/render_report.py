"""Ghi các bảng và dữ liệu hình của báo cáo từ ``results/``, rồi biên dịch ``report/bao_cao.tex`` bằng XeLaTeX.

Phụ trách: TV2.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.io import atomic_write_text  # noqa: E402
from src.reporting.latex import generated_files  # noqa: E402

REPORT = ROOT / "report"
SUBMISSION_PDF = REPORT / "Nhom01_BaoCao.pdf"
FIGURES = ("co_che", "bon_phuong_an", "vi_du_sinq", "duong_di", "nguong", "dau_ra", "phep_chieu", "tach_nguon",
           "mo_hinh_theo_nguong", "bac_hai", "nhieu_luoi", "thoi_gian", "nhom_toc_do", "nghich", "do_phu")


def compile_tex(engine: str, job: str, source: str, build: Path, timeout: int = 280) -> Path:
    """Biên dịch hai lượt (báo cáo: ba lượt) trong thư mục tạm, để ``report/`` không có tệp phụ."""
    command = [engine, "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={build}", f"-jobname={job}", source]
    for _ in range(3 if job == "bao_cao" else 2):  # mục lục đẩy số trang, nên báo cáo cần lượt thứ ba
        run = subprocess.run(command, cwd=REPORT, capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout)
        if run.returncode:
            log = run.stdout.decode("utf-8", "replace").splitlines()
            start = next((i for i, line in enumerate(log) if line.startswith("!")), max(0, len(log) - 20))
            raise SystemExit(f"{job}: " + "\n".join(log[start:start + 15]))
    text = (build / f"{job}.log").read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if line.startswith(("Overfull", "Missing character")) or "undefined" in line or "Output written" in line:
            print(f"{job}: {line}")
    return build / f"{job}.pdf"


def write_png(name: str) -> None:
    """Bản PNG của một hình cho README (GitHub không hiện PDF)."""
    from PIL import Image, ImageOps

    target = REPORT / f"latex/hinh/{name}.png"
    subprocess.run(["pdftocairo", "-png", "-r", "200", "-singlefile", str(target.with_suffix(".pdf")), str(target.with_suffix(""))],
                   check=True, capture_output=True)
    with Image.open(target) as image:
        padded = ImageOps.expand(image.convert("RGB"), border=24, fill="white")
    padded.save(target, optimize=True)


def main() -> None:
    """Ghi bảng, dựng hình rồi biên dịch báo cáo."""
    parser = argparse.ArgumentParser(description="Build the A3 report from report/bao_cao.tex and results/.")
    parser.add_argument("--data-only", action="store_true", help="only write report/latex/bang and report/latex/data")
    parser.add_argument("--keep-figures", action="store_true", help="reuse the figure PDFs in report/latex/hinh")
    args = parser.parse_args()
    for name, text in generated_files(ROOT / "results").items():
        atomic_write_text(REPORT / "latex" / name, text)
    if args.data_only:
        return
    engine = shutil.which("xelatex")
    if engine is None:
        raise SystemExit("xelatex not found: install TeX Live or MiKTeX, or use --data-only")
    with TemporaryDirectory(prefix="a3-report-") as directory:
        build = Path(directory)
        if not args.keep_figures:
            figure = lambda name: shutil.copyfile(
                compile_tex(engine, name, rf"\def\tenhinh{{{name}}}\input{{latex/hinh/khung}}", build), REPORT / f"latex/hinh/{name}.pdf")
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(figure, FIGURES))
        if shutil.which("pdftocairo"):
            for name in FIGURES:
                write_png(name)
        else:
            print("pdftocairo not found: the PNG figures of README.md were not updated")
        shutil.copyfile(compile_tex(engine, "bao_cao", "bao_cao.tex", build), SUBMISSION_PDF)


if __name__ == "__main__":
    main()
