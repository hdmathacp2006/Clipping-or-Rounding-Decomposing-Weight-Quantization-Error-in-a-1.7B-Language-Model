"""The code map in README.md is complete, and no module calls a layer above its own."""
from __future__ import annotations

import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def code_map() -> dict[str, int]:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return {name: int(layer) for layer, name in re.findall(r"^\| (\d) \| \[\w+\.py\]\(src/(\w+)\.py\) \|", text, re.M)}


def imported(path: Path) -> set[str]:
    """Modules of ``src`` used by one file, including imports inside functions."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module == "src":
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("src."):
            found.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            found |= {alias.name.split(".")[1] for alias in node.names if alias.name.startswith("src.")}
    return found


def test_code_map_lists_every_module() -> None:
    assert set(code_map()) == {p.stem for p in (ROOT / "src").glob("*.py")} - {"__init__"}


def test_no_module_calls_a_higher_layer() -> None:
    layer = code_map()
    wrong = [f"{name} -> {used}" for name in layer for used in imported(ROOT / "src" / f"{name}.py")
             if layer[used] > layer[name]]
    assert not wrong
