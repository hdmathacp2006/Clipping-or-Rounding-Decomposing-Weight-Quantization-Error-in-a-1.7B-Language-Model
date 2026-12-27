"""Chạy tất cả hoặc vài thí nghiệm, rồi ghép ``results/ket_qua.csv``.

Mỗi thí nghiệm lưu phần của mình ở ``results/ket_qua/<tên>.csv``. ``results/thi_nghiem.json`` ghi những thí nghiệm đã xong
và mã băm của ``config.yaml`` lúc chạy: đổi cấu hình thì mọi phần cũ bị coi là chưa chạy, nên bảng chính không bao giờ trộn
hai cấu hình. ``results/nhat_ky_chay.txt`` là nhật ký của lượt chạy, ``results/cau_hinh.yaml`` là bản sao cấu hình đã dùng.
Phụ trách: TV1.
"""
from __future__ import annotations

import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from src.core.config import Config
from src.core.io import atomic_write_text, read_csv_rows, read_json, save_table, write_json
from src.pipeline.registry import ROW_ORDER, by_name, with_needs


def state_file(config: Config) -> Path:
    """Đường dẫn tệp trạng thái."""
    return config.path("results") / "thi_nghiem.json"


def finished(config: Config) -> set[str]:
    """Tên các thí nghiệm đã xong với đúng cấu hình hiện tại."""
    path = state_file(config)
    if not path.exists():
        return set()
    state = read_json(path)
    return set(state["da_xong"]) if state["config_sha256"] == config.fingerprint else set()


def mark(config: Config, done: set[str]) -> None:
    """Ghi trạng thái; tên xếp theo thứ tự chạy để hai lượt cho ra tệp giống hệt."""
    write_json(state_file(config), {"config_sha256": config.fingerprint, "da_xong": [n for n in by_name() if n in done]})


def assemble(config: Config, done: set[str]) -> bool:
    """Nối các phần thành ``ket_qua.csv`` theo ``ROW_ORDER``; thiếu phần nào thì giữ nguyên bảng cũ và trả ``False``."""
    missing = [name for name in ROW_ORDER if name not in done]
    if missing:
        print(f"Chưa ghép lại ket_qua.csv, còn thiếu: {', '.join(missing)}", flush=True)
        return False
    folder = config.path("results") / "ket_qua"
    save_table(config.path("results") / "ket_qua.csv", [r for name in ROW_ORDER for r in read_csv_rows(folder / f"{name}.csv")])
    return True


def open_log(config: Config, plan: list[str], fresh: bool) -> Path:
    """Chép cấu hình vào ``results/`` và ghi đầu nhật ký; chạy lẻ (``fresh`` sai) thì ghi nối vào nhật ký cũ."""
    results = config.path("results")
    log = results / "nhat_ky_chay.txt"
    atomic_write_text(results / "cau_hinh.yaml", config.text)
    packages = ", ".join(f"{name} {version(name)}" for name in ("numpy", "matplotlib", "PyYAML"))
    head = [f"Bắt đầu {datetime.now():%Y-%m-%d %H:%M:%S}: {'chạy toàn bộ' if fresh else 'chạy lẻ'}, {len(plan)} thí nghiệm",
            f"Python {platform.python_version()} trên {platform.system()} {platform.machine()}; {packages}",
            f"Seed {config['seed']}; SHA-256 của cấu hình {config.fingerprint}",
            f"{'thí nghiệm':<18} {'phụ trách':<9} {'dòng':>5} {'giây':>7}"]
    before = "" if fresh or not log.exists() else log.read_text(encoding="utf-8") + "\n"
    atomic_write_text(log, before + "\n".join(head) + "\n")
    return log


def note(log: Path, line: str) -> None:
    """Thêm một dòng vào nhật ký ngay khi có, nên lượt chạy dở vẫn cho biết đã dừng ở đâu."""
    with log.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")


def run(config: Config, only: list[str] | None = None) -> None:
    """Chạy mọi thí nghiệm từ đầu, hoặc chỉ ``only`` cùng những thí nghiệm chúng cần mà chưa có kết quả."""
    known, done = by_name(), finished(config) if only else set()
    plan = with_needs(only, done) if only else list(known)
    extra = [name for name in plan if only and name not in only]
    if extra:
        print(f"Chạy thêm vì chưa có kết quả với cấu hình này: {', '.join(extra)}", flush=True)
    start, log = perf_counter(), open_log(config, plan, fresh=not only)
    done -= set(plan)
    for number, name in enumerate(plan, start=1):
        print(f"[{number}/{len(plan)}] {name}: {known[name].question}", flush=True)
        begun = perf_counter()
        rows = known[name].run(config)
        if rows:
            save_table(config.path("results") / "ket_qua" / f"{name}.csv", rows)
        done.add(name)
        mark(config, done)
        note(log, f"{name:<18} {known[name].owner:<9} {len(rows or []):>5} {perf_counter() - begun:>7.1f}")
        print(f"      xong sau {perf_counter() - begun:.1f} s, tổng {perf_counter() - start:.1f} s", flush=True)
    complete = assemble(config, done)
    note(log, f"Kết thúc {datetime.now():%Y-%m-%d %H:%M:%S}, tổng {perf_counter() - start:.1f} s; "
              f"ket_qua.csv {'đã ghép lại' if complete else 'giữ nguyên'}")


def listing() -> str:
    """Bảng chữ cho ``--list``: tên, người phụ trách, thời gian, câu hỏi và điều kiện."""
    lines = [f"{'tên':<16} {'ai':<4} {'giây':>5}  câu hỏi"]
    for e in by_name().values():
        needs = f" (cần: {', '.join(e.needs)})" if e.needs else ""
        lines.append(f"{e.name:<16} {e.owner:<4} {e.seconds:>5}  {e.question}{needs}")
    return "\n".join(lines)
