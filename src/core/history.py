"""Phán quyết không tính lại được nữa, vì phương án mà chúng nói tới đã bị bỏ khỏi đồ án.

``data/lich_su/phan_quyet_cu.csv`` giữ chúng đúng như lúc in ở commit ghi trên từng dòng, có kiểm SHA-256. Nhờ vậy một dự đoán
sai vẫn được báo cáo dù mã của nó không còn.
"""
from __future__ import annotations

from typing import Any

from src.core.config import Config
from src.core.io import read_csv_rows, read_json, verify_inventory


def only_current(config: Config, entries: dict[str, Any]) -> dict[str, Any]:
    """Các mục của một lượt đã lưu thuộc phương án có người phụ trách trong ``owners`` của ``config.yaml``."""
    return {name: entry for name, entry in entries.items() if name.startswith(tuple(config["owners"]))}


def frozen_verdicts(config: Config, names: tuple[str, ...]) -> list[dict[str, str]]:
    """Các dòng lưu trữ ứng với ``names``, theo đúng thứ tự đó."""
    folder = config.path("history")
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    rows = {r["experiment"]: r for r in read_csv_rows(folder / "phan_quyet_cu.csv")}
    return [rows[name] for name in names]
