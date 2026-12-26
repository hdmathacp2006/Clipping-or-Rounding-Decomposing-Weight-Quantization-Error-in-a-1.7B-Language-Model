"""Đọc ghi CSV/JSON, kiểm SHA-256 và đo đỉnh bộ nhớ. Mọi tệp được ghi qua tệp tạm nên không bao giờ dở dang."""
from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence


class ProcessMemoryCounters(ctypes.Structure):
    """Cấu trúc ``PROCESS_MEMORY_COUNTERS`` của Windows, dùng để hỏi đỉnh RSS."""

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Ghi ``text`` (UTF-8) vào tệp tạm cùng thư mục rồi đổi tên thành ``path``; trả ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(target)
    return target


def write_json(path: str | Path, payload: Any) -> Path:
    """Ghi JSON với khóa đã xếp thứ tự, để hai lượt chạy cho ra tệp giống hệt."""
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return atomic_write_text(path, text)


def read_json(path: str | Path) -> Any:
    """Nội dung của một tệp JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_csv_value(value: Any) -> str:
    """Chuỗi ghi vào ô CSV; số thực dùng cách viết ngắn nhất đọc lại được đúng giá trị."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def write_csv_rows(
    path: str | Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, Any]],
) -> Path:
    """Ghi các dòng ra CSV theo thứ tự cột ``fieldnames``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: format_csv_value(row.get(col, "")) for col in fieldnames})
    temp.replace(target)
    return target


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Mọi dòng của một CSV, mỗi dòng là ``{tên cột: chuỗi}``."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save_table(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    """Ghi một bảng ra CSV; báo ``ValueError`` nếu bảng rỗng hoặc có dòng thừa hay thiếu cột."""
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"Cannot save empty table to {path}.")
    columns = set(materialized[0])
    for index, row in enumerate(materialized):
        if set(row) != columns:
            raise ValueError(f"Row {index} of {path} differs in columns: {sorted(columns ^ set(row))}")
    return write_csv_rows(path, tuple(materialized[0]), materialized)


def save_tables(folder: str | Path, tables: dict[str, Iterable[dict[str, Any]]]) -> None:
    """Ghi mỗi bảng của ``tables`` thành ``<folder>/<tên bảng>.csv``."""
    for name, rows in tables.items():
        save_table(Path(folder) / f"{name}.csv", rows)


def read_numbers(path: str | Path) -> list[dict[str, Any]]:
    """Đọc CSV như ``read_csv_rows`` nhưng đổi các ô là số sang ``float``; ô chữ và ô trống giữ nguyên."""
    def number(cell: str) -> Any:
        """Đổi một ô sang ``float`` nếu được."""
        try:
            return float(cell)
        except ValueError:
            return cell

    return [{key: number(cell) for key, cell in row.items()} for row in read_csv_rows(path)]


def largest_gap(path: str | Path, rows: Iterable[dict[str, Any]], keys: tuple[str, ...], values: tuple[str, ...]) -> tuple[int, float]:
    """So ``rows`` vừa tính với CSV ở ``path``: ``(số dòng, độ lệch tương đối lớn nhất)`` trên các cột ``values``.

    Hai bảng được ghép theo các cột ``keys``; báo ``ValueError`` nếu chúng không có cùng bộ dòng.
    """
    new, saved = ({tuple(r[k] for k in keys): r for r in table} for table in (rows, read_numbers(path)))
    if new.keys() != saved.keys():
        raise ValueError(f"{path}: rows differ from the saved table")
    gaps = [abs(r[v] - saved[k][v]) / (abs(saved[k][v]) or 1.0) for k, r in new.items() for v in values]
    return len(new), float(max(gaps))


def aligned(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cho mọi dòng cùng một bộ cột (ô không có giá trị để trống), để ``save_table`` nhận."""
    rows = list(rows)
    columns = dict.fromkeys(key for row in rows for key in row)
    return [{key: row.get(key, "") for key in columns} for row in rows]


def sha256_file(path: str | Path, chunk_bytes: int = 1_048_576) -> str:
    """SHA-256 của một tệp, đọc từng khúc ``chunk_bytes``."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def verify_inventory(directory: str | Path, expected: dict[str, str]) -> None:
    """Báo lỗi nếu một tệp trong ``expected`` (tên → SHA-256) bị thiếu hoặc đã đổi nội dung."""
    base = Path(directory)
    for rel_name, expected_hash in expected.items():
        file_path = base / rel_name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing inventory file: {file_path}")
        actual_hash = sha256_file(file_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {file_path}: expected {expected_hash}, got {actual_hash}"
            )


def host_peak_rss_bytes() -> int:
    """Đỉnh RSS của tiến trình hiện tại, tính bằng byte; ``0`` nếu hệ điều hành không cho biết."""
    if sys.platform == "win32":
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else 0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        multiplier = 1 if sys.platform == "darwin" else 1024
        return int(usage) * multiplier
    except ImportError:
        return 0


def ensure_clean_dir(path: str | Path) -> Path:
    """Tạo thư mục nếu chưa có và trả đường dẫn của nó."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def print_progress(
    step: int,
    total: int,
    label: str,
    detail: str = "",
    width: int = 20,
) -> None:
    """In một dòng tiến độ dạng thanh ASCII; ``step`` đếm từ 1."""
    ratio = min(1.0, max(0.0, step / max(1, total)))
    filled = int(round(ratio * width))
    bar = "#" * filled + "-" * (width - filled)
    suffix = f" | {detail}" if detail else ""
    print(f"[{step:3d}/{total:3d} | {bar} {ratio * 100:5.1f}%] {label}{suffix}", flush=True)
