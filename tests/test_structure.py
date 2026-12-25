"""Cấu trúc mã: sơ đồ trong README đủ tệp, không gọi ngược tầng, tệp ngắn, hàm ngắn, có docstring."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from src.pipeline.registry import EXPERIMENTS, ROW_ORDER

ROOT = Path(__file__).resolve().parents[1]
SOURCES = sorted(p for p in (ROOT / "src").rglob("*.py") if p.name != "__init__.py")
LAYER = {"core": 1, "quant": 2, "experiments": 3, "gpu": 3, "predictions": 4, "reporting": 5, "pipeline": 6}
MAX_FILE_LINES, MAX_FUNCTION_LINES = 500, 60


def imported(path: Path) -> set[str]:
    """Các thư mục con của ``src`` mà một tệp dùng, kể cả import nằm trong hàm."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("src"):
            found |= {node.module.split(".")[1]} if "." in node.module else {alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name.split(".")[1] for alias in node.names if alias.name.startswith("src.")}
    return found


def test_code_map_lists_every_module() -> None:
    """Bảng trong README có đúng mọi tệp của ``src`` và đúng tầng."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    listed = {name: int(layer) for layer, name in re.findall(r"^\| (\d) \| \[[\w/]+\.py\]\(src/([\w/]+)\.py\) \|", text, re.M)}
    assert listed == {p.relative_to(ROOT / "src").with_suffix("").as_posix(): LAYER[p.parent.name] for p in SOURCES}


@pytest.mark.parametrize("path", SOURCES, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_module_is_small_documented_and_calls_downwards(path: Path) -> None:
    """Mỗi tệp dưới 500 dòng, mọi lớp và hàm có docstring, hàm không quá 60 dòng, chỉ gọi tầng dưới hoặc cùng tầng."""
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    assert len(text.splitlines()) < MAX_FILE_LINES
    assert ast.get_docstring(tree)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            assert ast.get_docstring(node), f"{node.name}: thiếu docstring"
        if isinstance(node, ast.FunctionDef):
            assert node.end_lineno - node.lineno < MAX_FUNCTION_LINES, f"{node.name}: quá dài"
    assert not [used for used in imported(path) if LAYER[used] > LAYER[path.parent.name]]


@pytest.mark.parametrize("experiment", EXPERIMENTS, ids=lambda e: e.name)
def test_experiment_module_says_how_to_run_it_alone(experiment) -> None:
    """Đầu mỗi tệp thí nghiệm có đầu vào, đầu ra, người phụ trách và lệnh chạy riêng đúng tên."""
    path = ROOT / (experiment.module.replace(".", "/") + ".py")
    text = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
    assert f"--only {experiment.name}" in text and "Đầu ra" in text and "Đầu vào" in text and experiment.owner in text


def test_registry_is_consistent() -> None:
    """Thí nghiệm chỉ cần những thứ chạy trước nó; mọi phần của ``ket_qua.csv`` có đúng một nguồn."""
    names = [e.name for e in EXPERIMENTS]
    assert len(set(names)) == len(names)
    assert all(names.index(need) < names.index(e.name) for e in EXPERIMENTS for need in e.needs)
    assert sorted(ROW_ORDER) == sorted(e.name for e in EXPERIMENTS if e.to_rows)
