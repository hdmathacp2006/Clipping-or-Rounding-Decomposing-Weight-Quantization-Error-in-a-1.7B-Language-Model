"""Hàm định dạng dùng chung cho các bảng Markdown của báo cáo."""
from __future__ import annotations

from pathlib import Path


def grid(columns: tuple[str, ...], rows) -> str:
    """Một bảng Markdown dựng từ các dòng đang có trong bộ nhớ."""
    lines = [columns, ["---"] * len(columns), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def table(title: str, source: str, columns: tuple[str, ...], rows) -> str:
    """Bảng của ``grid`` kèm tiêu đề và liên kết tới CSV nguồn."""
    return f"### {title}\n\n{grid(columns, rows)}\n\n[Nguồn · {source}](../results/{source})"


def short(value: str) -> str:
    """Số viết gọn, dấu phẩy thập phân."""
    return f"{float(value):.3g}" if value else "—"


def vn(value, spec: str) -> str:
    """Số có dấu phẩy thập phân và dấu trừ đúng kiểu, theo định dạng ``spec``."""
    return format(float(value), spec).replace(".", ",").replace("-", "−")


def pct(value) -> str:
    """Phân vị dạng ``P99,75``."""
    return f"P{100 * float(value):g}".replace(".", ",")


NAMES = {"minmax": "MinMax (per-tensor)", "group128_quant": "Group128", "group128_asym": "Group128Asym", "sinq128": "SINQ128"}


def model_folder(results: Path) -> Path:
    """Thư mục kết quả của lượt ``matrix`` đầy đủ mới nhất."""
    return sorted(results.glob("matrix/*/full/format_comparison.csv"))[-1].parent


VERDICT = {"correct": "Đúng", "wrong": "**Sai**", "untested": "Chưa kiểm được", "insufficient": "Chưa đủ mẫu", "unstable": "Không ổn định", "not_measured": "Chưa đo"}
OWNER = {f"ThanhVien{i}": f"TV{i}" for i in range(1, 5)}
