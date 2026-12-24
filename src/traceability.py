"""Trace every decimal number and whole percentage in the report prose to named cells of ``results/``.

``report/nguon_so.csv`` has one row per number and section: ``muc`` (heading number), ``so`` (the text as
printed), ``nguon`` (cells ``file | column | condition``, several joined by `` ;; `` and called a, b, c, ...)
and ``cong_thuc`` (an expression in a, b, c). A condition is ``col=value`` or ``col>value`` / ``col<value`` /
``col~text`` (contains), joined by ``&``. ``config.yaml | key.path |`` reads a parameter.
The expression must reproduce the number after rounding to the printed decimals.
"""
from __future__ import annotations

import csv
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

SUPERSCRIPT = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
NUMBER = re.compile(r"(?<![\w.,/])(−?\d+(?:\.\d{3})*,\d+)(?:\s*·\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)|e([−-]\d+))?(%?)"
                    r"|(?<![\w.,/])(−?\d+%)")
FUNCTIONS = {name: getattr(np, name) for name in ("min", "max", "median", "mean", "sum", "abs", "exp", "sqrt", "std", "log10")}


def prose_numbers(markdown: str):
    """Yield ``(section, text, value, half_unit)`` for every decimal number and whole percentage of report/bao_cao.md,
    hand-typed tables included (generated tables are placeholders there). "95%" naming a confidence level is skipped."""
    section = "0"
    for line in markdown.splitlines():
        heading = re.match(r"#{2,3} (\d+(?:\.\d+)?)", line)
        if heading:
            section = heading.group(1)
        if line.startswith("#"):
            continue
        clean = re.sub(r"\]\([^)]*\)", "]", line)  # link targets and file names are not measurements
        for match in NUMBER.finditer(clean):
            mantissa, power, exponent, percent, whole = match.groups()
            if whole:
                if not (whole == "95%" and clean[: match.start()].endswith(("CI ", "percentile "))):
                    yield section, whole, float(whole[:-1].replace("−", "-")), 0.5
                continue
            digits = mantissa.replace("−", "-").replace(".", "")
            scale = int((power or "").translate(SUPERSCRIPT) or (exponent or "0").replace("−", "-"))
            decimals = len(digits.split(",")[1])
            yield section, match.group(0), float(digits.replace(",", ".")) * 10.0**scale, 0.5 * 10.0 ** (scale - decimals)


@lru_cache(maxsize=None)
def _table(path: str) -> tuple[dict, ...]:
    with open(path, encoding="utf-8", newline="") as handle:
        return tuple(csv.DictReader(handle))


def _same(cell: str, wanted: str) -> bool:
    try:
        return math.isclose(float(cell), float(wanted), rel_tol=1e-9)
    except ValueError:
        return cell == wanted


def _matches(row: dict, condition: str) -> bool:
    for part in filter(None, (p.strip() for p in condition.split("&"))):
        column, operator, wanted = re.match(r"(\w+)\s*(=|>|<|~)\s*(.*)$", part).groups()
        cell = row[column]
        if operator == "=" and not _same(cell, wanted) or operator == "~" and wanted not in cell:
            return False
        if operator in "<>" and (cell == "" or not (float(cell) > float(wanted) if operator == ">" else float(cell) < float(wanted))):
            return False
    return True


def cells(root: Path, source: str) -> np.ndarray:
    """Numeric cells named by one ``file | column | condition`` reference."""
    path, column, condition = (part.strip() for part in source.split("|"))
    if path == "config.yaml":
        import yaml

        value = yaml.safe_load((root / path).read_text(encoding="utf-8"))
        for key in column.split("."):
            value = value[int(key)] if isinstance(value, list) or key not in value else value[key]
        return np.atleast_1d(np.asarray(value, dtype=float))
    found = [row[column] for row in _table(str(root / "results" / path)) if _matches(row, condition)]
    if not found:
        raise LookupError(f"No row for {source}")
    return np.array([float({"true": 1, "false": 0}.get(v.lower(), v)) for v in found if v != ""])


def evaluate(root: Path, sources: str, formula: str) -> float:
    names = {chr(97 + i): cells(root, s) for i, s in enumerate(sources.split(" ;; "))}
    value = np.asarray(eval(formula, {"__builtins__": {}}, {**FUNCTIONS, **names}))  # expressions live in this repo
    if value.size != 1:
        raise ValueError(f"{sources}: formula {formula!r} gives {value.size} values, expected one")
    return float(value.reshape(-1)[0])


def problems(root: Path, markdown: str, registry: list[dict]) -> list[str]:
    """Numbers without a source, sources that give another value, and registry rows no longer used."""
    found: list[str] = []
    rows: dict[tuple[str, str], list[dict]] = {}
    for row in registry:
        rows.setdefault((row["muc"], row["so"]), []).append(row)
    used = set()
    for section, text, value, half in prose_numbers(markdown):
        used.add((section, text))
        entries = rows.get((section, text))
        if not entries:
            found.append(f"§{section} {text}: no source")
            continue
        for row in entries:
            measured = evaluate(root, row["nguon"], row["cong_thuc"])
            shown = abs(measured) if value >= 0 else measured  # "giảm 11,5%" states the sign in words
            if abs(shown - value) > half * (1 + 1e-6):
                found.append(f"§{section} {text}: {row['nguon']} [{row['cong_thuc']}] gives {measured:.6g}")
    found += [f"§{section} {text}: listed but not in the report" for section, text in rows if (section, text) not in used]
    return sorted(set(found))
