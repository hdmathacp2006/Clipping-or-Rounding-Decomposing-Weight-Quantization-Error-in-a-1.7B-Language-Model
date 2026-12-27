"""Cấu trúc mã: sơ đồ trong README đủ tệp, không gọi ngược tầng, tệp ngắn, hàm ngắn, có docstring."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from src.core.config import Config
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


def test_work_division_lists_every_owned_file() -> None:
    """Bảng cuối của ``phan_cong.md`` có đúng mọi tệp mã ghi người phụ trách, dưới đúng người đó; phương án khớp ``config.yaml``."""
    text = (ROOT / "report/phan_cong.md").read_text(encoding="utf-8")
    table = text[text.index("**Mọi tệp mã có người phụ trách.**"):]
    listed = {(owner, path) for owner, row in re.findall(r"^\| [^|]+ \((TV\d)\) \|(.*)$", table, re.M) for path in re.findall(r"\.\./([\w/]+\.py)", row)}
    written = set()
    for path in [*SOURCES, *(ROOT / "scripts").glob("*.py")]:
        line = re.search(r"Phụ trách: (.+)", ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or "")
        written |= {(owner, path.relative_to(ROOT).as_posix()) for owner in re.findall(r"TV\d", line[1] if line else "")}
    assert listed == written
    owners = Config.load(ROOT / "config.yaml")["owners"]
    files = {"minmax": "tv1_minmax", "group128_asym": "tv2_group128_asym", "sinq128": "tv3_sinq", "group128_quant": "tv4_group128"}
    for method, stem in files.items():
        assert (owners[method].replace("ThanhVien", "TV"), f"src/quant/{stem}.py") in written


def test_every_criterion_is_read_and_none_is_buried_in_code() -> None:
    """Mức bác bỏ của dự đoán nằm trong ``config.yaml``: khóa nào cũng được mã đọc, và mã chấm không so với số thập phân viết sẵn."""
    config = Config.load(ROOT / "config.yaml")
    code = {p: p.read_text(encoding="utf-8") for p in SOURCES}
    groups = [config["four_methods_criteria"], config["deployment_criteria"], config["limits_criteria"], config["mechanism"]["criteria"],
              *(v for k, v in config["a3"].items() if k.endswith("_criteria"))]
    unread = [key for group in groups for key in group if not any(f'"{key}"' in text for text in code.values())]
    assert len(groups) == 7 and unread == []
    compared = [(p, node) for p, text in code.items() if p.parent.name == "predictions"
                for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Compare)]
    assert len(compared) > 40
    buried = [f"{p.name}:{node.lineno} {ast.unparse(node)}" for p, node in compared if ast.unparse(node.left) != "p"  # p: một mức percentile
              for c in (node.left, *node.comparators) if isinstance(c, ast.Constant) and isinstance(c.value, float) and c.value not in (0.0, 1.0)]
    assert buried == []


def test_registry_is_consistent() -> None:
    """Thí nghiệm chỉ cần những thứ chạy trước nó; mọi phần của ``ket_qua.csv`` có đúng một nguồn."""
    names = [e.name for e in EXPERIMENTS]
    assert len(set(names)) == len(names)
    assert all(names.index(need) < names.index(e.name) for e in EXPERIMENTS for need in e.needs)
    assert sorted(ROW_ORDER) == sorted(e.name for e in EXPERIMENTS if e.to_rows)
