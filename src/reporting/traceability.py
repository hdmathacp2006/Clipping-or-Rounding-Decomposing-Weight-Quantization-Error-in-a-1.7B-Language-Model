"""Dò nguồn của mọi con số gõ trong báo cáo về đúng ô trong ``results/``.

Kiểm số thập phân, phần trăm, số đếm dạng "15/21" và số nguyên. Thân bảng dưới ``report/latex/bang`` sinh từ CSV nên được
``tests/test_traceability.py`` so trực tiếp.

``report/nguon_so.csv`` có một dòng cho mỗi số ở mỗi mục: ``muc`` (số mục), ``so`` (chữ in ra), ``nguon`` (các ô
``tệp | cột | điều kiện``, nối bằng `` ;; ``, gọi là a, b, c...) và ``cong_thuc`` (biểu thức theo a, b, c). Điều kiện là ``cột=giá trị``,
``cột>giá trị``, ``cột<giá trị`` hoặc ``cột~chữ`` (có chứa), nối bằng ``&``. Cột ``measured@2`` là số thập phân thứ hai trong ô chữ,
``measured$2`` là số thứ hai thuộc loại bất kỳ (nguyên, dấu chấm hay dấu phẩy); cột
``#`` cho 1 ở mỗi dòng khớp, để đếm. Phân số thuần lý thuyết viết ``{14}/15`` trong tệp nguồn thì không bị dò.
``cau_hinh.yaml | khóa.con |`` đọc một tham số từ bản sao cấu hình mà ``run_all.py`` để trong ``results/``. Biểu thức phải cho lại đúng số đã in sau khi làm tròn.

``report/nguon_so_nguyen.csv`` làm việc đó cho số nguyên: ``so``, ``cum`` (cụm chữ chứa số ấy trong báo cáo), ``nguon`` và ``cong_thuc``. Mọi số
nguyên từ ba chữ số trở lên phải có dòng; số ngắn hơn có dòng khi nó là số đo. ``nguon`` trống nghĩa là hằng số theo định nghĩa.
Phụ trách: TV3.
"""
from __future__ import annotations

import csv
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml


WHOLE = re.compile(r"(?<![\w.,/^{–−-])(\d{1,3}(?:\.\d{3})+|\d{3,})(?![\w/}%]|[.,]\d)")
SUPERSCRIPT = str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789")
HEADING = re.compile(r"#{2,3} (\d+(?:\.\d+)?|[A-Z](?:\.\d+)?(?= ))")  # "## 3. Tên", "### 3.2 Tên", "### B Tên", "### B.1 Tên"
NUMBER = re.compile(r"(?<![\w.,/])(−?\d+(?:\.\d{3})*,\d+)(?:\s*·\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)|e([−-]\d+))?(%?)"
                    r"|(?<![\w.,/])(−?\d+(?:%|(?=–\d+%)))|(?<![\w.,/])(\d+/\d+)(?![\w,/])")
FUNCTIONS = {name: getattr(np, name) for name in ("min", "max", "median", "mean", "sum", "abs", "exp", "sqrt", "std", "log10", "size")}
TO_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Tương quan hạng (các cột được dò không có giá trị trùng)."""
    ranks = [np.argsort(np.argsort(v)) for v in (a, b)]
    return float(np.corrcoef(*ranks)[0, 1])


FUNCTIONS["spearman"] = spearman
FUNCTIONS["erf"] = np.vectorize(math.erf)


def report_text(tex: str) -> str:
    r"""``report/bao_cao.tex`` thành chữ thường, tiêu đề dạng ``## 1. Tên`` đánh số như LaTeX.

    Phụ lục ``\phuluc{A}{Tên}`` thành ``### A Tên``, mục con ``\phulucmuc{Tên}`` thành ``### A.1 Tên``. Bỏ chú thích, tham chiếu, tên tệp, mô tả cột và lệnh chèn bảng sinh tự động; liên kết giữ dạng ``[nhãn](đích)``;
    ``$2,7\cdot10^{-4}$`` thành ``2,7·10⁻⁴``.
    """
    body = re.sub(r"(?<!\\)%.*", "", tex.split(r"\begin{document}")[-1].split(r"\begin{thebibliography}")[0]
                  + tex.partition(r"\end{thebibliography}")[2])
    body = re.sub(r"\\repo\{([^}]*)\}\{([^}]*)\}", r"[\2](\1)", body)
    body = re.sub(r"\\kq\{([^}]*)\}", r"[csv](results/\1)", body)
    body = re.sub(r"\\(?:label|ref|eqref|cite|bang|hinh|vspace\*?|hspace\*?|setlength\{[^}]*\})\{[^}]*\}", "", body)
    body = re.sub(r"\\begin\{(minipage|tabular[*x]?|table|figure|thebibliography)\}.*", "", body)
    body = re.sub(r"\\\\\[[^\]]*\]", " ", body)
    count = [0, 0]

    def heading(match: re.Match) -> str:
        """Đánh số tiêu đề kế tiếp."""
        if match[1]:
            count[1] += 1
            return f"\n### {count[0]}.{count[1]} {match[2]}\n"
        count[:] = [count[0] + 1, 0]
        return f"\n## {count[0]}. {match[2]}\n"

    letter = ["", 0]

    def appendix(match: re.Match) -> str:
        """Tiêu đề phụ lục mở chữ cái mới; tiêu đề mục con đánh số lại từ 1 trong mỗi phụ lục."""
        letter[:] = [match[1], 0] if match[1] else [letter[0], letter[1] + 1]
        return f"\n### {letter[0]} {match[2]}\n" if match[1] else f"\n### {letter[0]}.{letter[1]} {match[3]}\n"

    body = re.sub(r"\\phuluc(?:\{([A-Z])\}\{(.*)\}|muc\{(.*)\})", appendix, body)
    body = re.sub(r"\\(sub)?section\{(.*)\}", heading, body)
    body = re.sub(r"\s*\\cdot\s*10\^\{?(-?\d+)\}?", lambda m: "·10" + m[1].translate(TO_SUPERSCRIPT), body)
    body = body.replace("{,}", ",").replace(r"\%", "%").replace(r"\,", "").replace("$", "").replace(r"\_", "_")
    body = re.sub(r"\\[A-Za-z]+", " ", body)
    return re.sub(r"(?<![\w}).])-(?=\d)", "−", body)


def prose_numbers(markdown: str):
    """Lần lượt trả ``(mục, chữ, giá trị, nửa đơn vị cuối)`` của mọi số cần nguồn.

    Bỏ qua "95%" khi nó chỉ mức tin cậy. Với số đếm "15/21", giá trị là số đầu.
    """
    section = "0"
    for line in markdown.splitlines():
        heading = HEADING.match(line)
        if heading:
            section = heading.group(1)
        if line.startswith("#"):
            continue
        clean = re.sub(r"\]\([^)]*\)", "]", line)  # đích liên kết và tên tệp không phải số đo
        for match in NUMBER.finditer(clean):
            mantissa, power, exponent, percent, whole, count = match.groups()
            if count:
                yield section, count, float(count.split("/")[0]), 0.4
                continue
            if whole:
                if not (whole == "95%" and clean[: match.start()].endswith(("CI ", "percentile "))):
                    yield section, whole, float(whole.rstrip("%").replace("−", "-")), 0.5
                continue
            digits = mantissa.replace("−", "-").replace(".", "")
            scale = int((power or "").translate(SUPERSCRIPT) or (exponent or "0").replace("−", "-"))
            decimals = len(digits.split(",")[1])
            yield section, match.group(0), float(digits.replace(",", ".")) * 10.0**scale, 0.5 * 10.0 ** (scale - decimals)


@lru_cache(maxsize=None)
def _table(path: str) -> tuple[dict, ...]:
    """Các dòng của một CSV, nhớ lại để không đọc nhiều lần."""
    with open(path, encoding="utf-8", newline="") as handle:
        return tuple(csv.DictReader(handle))


@lru_cache(maxsize=None)
def _settings(path: str) -> dict:
    """Bản sao cấu hình trong ``results/``, nhớ lại để không đọc nhiều lần."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def _same(cell: str, wanted: str) -> bool:
    """Một ô có bằng giá trị mong muốn không; số so theo giá trị, chữ so nguyên văn."""
    try:
        return math.isclose(float(cell), float(wanted), rel_tol=1e-9)
    except ValueError:
        return cell == wanted


def _matches(row: dict, condition: str) -> bool:
    """Một dòng có thỏa điều kiện không."""
    for part in filter(None, (p.strip() for p in condition.split("&"))):
        column, operator, wanted = re.match(r"(\w+)\s*(=|>|<|~)\s*(.*)$", part).groups()
        cell = row[column]
        if operator == "=" and not _same(cell, wanted) or operator == "~" and wanted not in cell:
            return False
        if operator in "<>" and (cell == "" or not (float(cell) > float(wanted) if operator == ">" else float(cell) < float(wanted))):
            return False
    return True


def cells(root: Path, source: str) -> np.ndarray:
    """Các ô số mà một tham chiếu ``tệp | cột | điều kiện`` chỉ tới."""
    path, column, condition = (part.strip() for part in source.split("|"))
    if path == "cau_hinh.yaml":
        value = _settings(str(root / "results" / path))
        for key in column.split("."):
            value = value[int(key)] if isinstance(value, list) or key not in value else value[key]
        return np.atleast_1d(np.asarray(value, dtype=float))
    column, _, position = column.partition("@")
    column, _, any_position = column.partition("$")
    if column == "#":
        return np.ones(sum(_matches(row, condition) for row in _table(str(root / "results" / path))))
    found = [row[column] for row in _table(str(root / "results" / path)) if _matches(row, condition)]
    if not found:
        raise LookupError(f"No row for {source}")
    if position:
        found = [re.findall(r"-?\d+\.\d+", text)[int(position) - 1] for text in found]
    if any_position:
        found = [re.findall(r"-?\d+(?:[.,]\d+)?", text.replace("−", "-"))[int(any_position) - 1].replace(",", ".") for text in found]
    return np.array([float({"true": 1, "false": 0}.get(v.lower(), v)) for v in found if v != ""])


def evaluate(root: Path, sources: str, formula: str) -> float:
    """Giá trị của biểu thức sau khi thay a, b, c bằng các ô nguồn."""
    names = {chr(97 + i): cells(root, s) for i, s in enumerate(sources.split(" ;; ")) if s}
    value = np.asarray(eval(formula, {"__builtins__": {}}, {**FUNCTIONS, **names}))  # biểu thức nằm trong repo này
    if value.size != 1:
        raise ValueError(f"{sources}: formula {formula!r} gives {value.size} values, expected one")
    return float(value.reshape(-1)[0])


def problems(root: Path, markdown: str, registry: list[dict]) -> list[str]:
    """Số không có nguồn, nguồn cho giá trị khác, và dòng khai báo không còn dùng."""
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


def whole_number_problems(root: Path, markdown: str, registry: list[dict]) -> list[str]:
    """Số nguyên chưa khai báo nguồn, nguồn cho giá trị khác, và cụm chữ không còn trong báo cáo. Bỏ qua phần trước mục 1."""
    body = markdown[markdown.index("## 1. "):]
    known = {row["so"] for row in registry}
    text = "\n".join(line for line in body.splitlines() if not line.startswith("#"))
    found = [f"{number}: no source" for number in WHOLE.findall(text) if number not in known]
    for row in registry:
        if row["so"] not in row["cum"] or row["cum"] not in text:
            found.append(f"{row['so']}: {row['cum']!r} is not in the report")
        value = abs(evaluate(root, row["nguon"], row["cong_thuc"]))
        if round(value) != int(row["so"].replace(".", "")):
            found.append(f"{row['so']}: {row['nguon']} [{row['cong_thuc']}] gives {value:.6g}")
    return sorted(set(found))
