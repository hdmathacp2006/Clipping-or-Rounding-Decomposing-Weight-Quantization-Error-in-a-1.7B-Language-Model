"""Every number typed in report/bao_cao.tex must follow from the cells named in report/nguon_so.csv.

Table bodies and figure data are generated from the CSVs instead; the last test compares them with ``results/``.
See src/reporting/traceability.py for the source format.
"""
import csv
import re
from pathlib import Path

import pytest

from src.reporting.latex import generated_files
from src.reporting.traceability import HEADING, problems, prose_numbers, report_text, whole_number_problems

ROOT = Path(__file__).resolve().parents[1]
REPORT = report_text((ROOT / "report/bao_cao.tex").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def registry(submitted_run) -> list[dict]:
    with (ROOT / "report/nguon_so.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_latex_is_read_as_numbered_sections_and_plain_numbers():
    tex = (r"\begin{document}\section{A}" "\n" r"\subsection{B}\label{x}" "\n" r"tăng 5,5\% % 9,9" "\n"
           r"$-2{,}7\cdot10^{-4}$ ở 3/21 tile, Bảng~\ref{t:1,5}")
    found = [(section, text) for section, text, *_ in prose_numbers(report_text(tex))]
    assert found == [("1.1", "5,5%"), ("1.1", "−2,7·10⁻⁴"), ("1.1", "3/21")]


def test_appendices_are_lettered_and_their_parts_numbered_afresh():
    tex = (r"\begin{document}\section{X}" "\n" r"\phuluc{A}{Một}\label{a}" "\n" r"\phulucmuc{Hai}" "\n" "tăng 5,5" "\n"
           r"\phuluc{B}{Ba}" "\n" "giảm 6,5" "\n" r"\phulucmuc{Bốn}\label{b}" "\n" "còn 7,5")
    assert [(section, text) for section, text, *_ in prose_numbers(report_text(tex))] == [("A.1", "5,5"), ("B", "6,5"), ("B.1", "7,5")]


def test_every_prose_number_follows_from_its_named_source(registry):
    assert len(list(prose_numbers(REPORT))) > 200  # the scanner still sees the prose
    assert problems(ROOT, REPORT, registry) == []


def test_changing_any_single_prose_number_is_caught(registry):
    """Injected error: add 3 to the last digit of each number in turn; every one of them must be reported."""
    section, missed, tried = "0", [], 0
    for line in REPORT.splitlines():
        heading = HEADING.match(line)
        section = heading.group(1) if heading else section
        for _, text, *_ in prose_numbers(line):
            digit = re.search(r"(,\d*)(\d)", text) or re.search(r"()(\d)(?:%|/|$)", text)
            changed = text[: digit.start(2)] + str((int(digit.group(2)) + 3) % 10) + text[digit.end(2):]
            fake = f"## {section} \n{changed}" + ("–99%" if changed.isdigit() else "")
            rows = [dict(r, so=changed) for r in registry if (r["muc"], r["so"]) == (section, text)]
            tried += 1
            if not any(f"{changed}: " in p and "gives" in p for p in problems(ROOT, fake, rows)):
                missed.append((section, text))
    assert tried > 200 and missed == []


def test_number_without_a_registered_source_is_caught(registry):
    extra = REPORT.replace("## 4. ", "PPL là 4,2424, tăng 42% ở 17/21 tile.\n\n## 4. ", 1)
    assert problems(ROOT, extra, registry) == [f"§3.8 {number}: no source" for number in ("17/21", "4,2424", "42%")]


def test_every_measured_whole_number_follows_from_its_named_source(submitted_run):
    """report/nguon_so_nguyen.csv: a wrong value, a missing row and an outdated phrase are all reported."""
    with (ROOT / "report/nguon_so_nguyen.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) > 40 and whole_number_problems(ROOT, REPORT, rows) == []
    for row in rows:
        wrong = dict(row, cong_thuc=f"({row['cong_thuc']})+1")
        assert any("gives" in p for p in whole_number_problems(ROOT, REPORT, [wrong])), row
    body = REPORT.replace("## 4. ", "Phép đo lặp 4.321 lần.\n\n## 4. ", 1)
    assert whole_number_problems(ROOT, body, rows) == ["4.321: no source"]


def test_results_keep_the_configuration_that_made_them():
    """Parameters quoted by the report are read from the copy that run_all.py leaves in results/."""
    assert (ROOT / "results/cau_hinh.yaml").read_text(encoding="utf-8") == (ROOT / "config.yaml").read_text(encoding="utf-8")


def test_generated_tables_and_figure_data_match_results(registry):
    """scripts/render_report.py was run after the last change of results/, and nobody edited its output."""
    folder = ROOT / "report/latex"
    generated = generated_files(ROOT / "results")
    assert {p.relative_to(folder).as_posix() for d in ("bang", "data") for p in (folder / d).iterdir()} == set(generated)
    assert [name for name, text in generated.items() if (folder / name).read_text(encoding="utf-8") != text] == []
