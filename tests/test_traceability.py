"""Every decimal number and whole percentage typed in the report must follow from the cells named in report/nguon_so.csv.

Most tables in report/bao_cao_full.md are generated from the CSVs; numbers in the prose and in the tables of
sections 5.1 and 7 are typed by hand, so each one names its file, column, row filter and formula. See src/traceability.py for the format.
"""
import csv
import re
from pathlib import Path

import pytest
import yaml

from src.io import read_csv_rows
from src.traceability import problems, prose_numbers

ROOT = Path(__file__).resolve().parents[1]
REPORT = (ROOT / "report/bao_cao.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def registry() -> list[dict]:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if config["seed"] != config["report_seed"]:
        pytest.skip("report prose quotes the submitted seed; other seeds change seed-dependent numbers")
    with (ROOT / "report/nguon_so.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_full_report_has_no_unfilled_table():
    path = ROOT / "report/bao_cao_full.md"
    if not path.exists():
        pytest.skip("run scripts/render_report.py to write bao_cao_full.md")
    assert "<!-- table:" not in path.read_text(encoding="utf-8")


def test_every_prose_number_follows_from_its_named_source(registry):
    assert len(list(prose_numbers(REPORT))) > 100  # the scanner still sees the prose
    assert problems(ROOT, REPORT, registry) == []


def test_changing_any_single_prose_number_is_caught(registry):
    """Injected error: add 3 to the last digit of each number in turn; every one of them must be reported."""
    lines = REPORT.splitlines()
    section, missed, tried = "0", [], 0
    for line in lines:
        heading = re.match(r"#{2,3} (\d+(?:\.\d+)?)", line)
        section = heading.group(1) if heading else section
        for _, text, *_ in prose_numbers(line):
            digit = re.search(r"(,\d*)(\d)", text) or re.search(r"()(\d)%", text)
            changed = text[: digit.start(2)] + str((int(digit.group(2)) + 3) % 10) + text[digit.end(2):]
            fake = f"## {section}\n{changed}"
            rows = [dict(r, so=changed) for r in registry if (r["muc"], r["so"]) == (section, text)]
            tried += 1
            if not any("gives" in p for p in problems(ROOT, fake, rows)):
                missed.append((section, text))
    assert tried > 100 and missed == []


def test_number_without_a_registered_source_is_caught(registry):
    extra = REPORT.replace("## 4. ", "PPL là 4,2424, tăng 42%.\n\n## 4. ", 1)
    assert problems(ROOT, extra, registry) == ["§3.5 4,2424: no source", "§3.5 42%: no source"]


def test_fine_grid_optima_in_section_3_match_the_table():
    """Percentiles such as P99,55 are names elsewhere, so the scanner skips them; these three are results."""
    rows = {r["granularity"]: r for r in read_csv_rows(ROOT / "results/a3/blocks_fine_summary.csv") if r["bits"] == "4"}
    for name in ("group", "tensor", "group_asym"):
        median, low, high = (f'P{100 * float(rows[name][k]):.2f}'.replace(".", ",") for k in ("median_p", "ci_low", "ci_high"))
        assert re.search(rf"{median}(, CI 95%)? \[{low}; {high}\]", REPORT), name
