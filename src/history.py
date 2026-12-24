"""Verdicts that can no longer be recomputed, because the method they were about has left the project.

``data/lich_su/phan_quyet_cu.csv`` holds them as printed at the commit named in each row, checked by SHA-256. A wrong
prediction stays visible after its code is gone.
"""
from __future__ import annotations

from typing import Any

from src.config import Config
from src.io import read_csv_rows, read_json, verify_inventory

RETIRED = "aciq_laplace"  # replaced on 24/12/2026; saved GPU runs from before still contain it


def without_retired(entries: dict[str, Any]) -> dict[str, Any]:
    """Entries of a saved run, minus those of the method that left the project."""
    return {name: entry for name, entry in entries.items() if not name.startswith(RETIRED)}


def frozen_verdicts(config: Config, names: tuple[str, ...]) -> list[dict[str, str]]:
    """Rows of the archive for ``names``, in that order."""
    folder = config.path("history")
    verify_inventory(folder, read_json(folder / "manifest.json")["files"])
    rows = {r["experiment"]: r for r in read_csv_rows(folder / "phan_quyet_cu.csv")}
    return [rows[name] for name in names]
