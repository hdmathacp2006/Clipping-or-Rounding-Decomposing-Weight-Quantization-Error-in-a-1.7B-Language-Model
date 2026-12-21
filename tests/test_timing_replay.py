"""Re-measuring on another machine must not break the pipeline, the main table or the report."""
import csv
from pathlib import Path

import pytest

from src.complexity import TIMING_REPORT, cache_crossings, replay_timing
from src.config import Config
from src.io import read_csv_rows, read_json, save_table

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = [dict(method="minmax", phase="select", theory_bytes_per_weight=8.0)]


def test_unknown_cache_sizes_are_written_as_blank_rows(tmp_path):
    """The OS may not report L2/L3 (VM, container, denied CIM query): the table says so, the run goes on."""
    path = save_table(tmp_path / "cache_levels.csv", cache_crossings({}, SUMMARY))
    assert [(r["level"], r["cache_bytes"], r["crossing_n"]) for r in read_csv_rows(path)] == [("L2", "", ""), ("L3", "", "")]
    known = list(cache_crossings({"L2": 1600, "L3": 3200}, SUMMARY))
    assert [r["crossing_n"] for r in known] == [100, 200]


def test_main_table_notes_hold_no_timing():
    """Section 5.4 of the brief: only thoi_gian_s and bo_nho_byte may differ between two runs."""
    with (ROOT / "results/ket_qua.csv").open(encoding="utf-8", newline="") as handle:
        assert [r["ghi_chu"] for r in csv.DictReader(handle) if "share" in r["ghi_chu"]] == []


def test_timing_replay_rebuilds_results_from_the_saved_run(tmp_path):
    config = Config.load(ROOT / "config.yaml")
    replay_timing(config, tmp_path)
    folder = config.path("snapshots") / config["analysis"]["timing_snapshot"]
    files = read_json(folder / "manifest.json")["files"]
    assert {"matmul_cost.csv", "timing_verdicts.csv", "large/complexity_slopes.csv"} <= set(files)
    for name in files:
        target = tmp_path / "tv3" / name if name.startswith("large/") else tmp_path / TIMING_REPORT / name
        assert target.read_bytes() == (folder / name).read_bytes()


@pytest.mark.parametrize("name", ("float16", "bfloat16", "int8_group", "int4_group", "float16_native"))
def test_report_quotes_the_matmul_ratios_of_the_saved_run(name):
    """Section 4.2 quotes each ratio in prose; whole numbers would escape test_traceability's scanner."""
    prose = (ROOT / "report/bao_cao.md").read_text(encoding="utf-8").split("### 4.2")[1].split("### 4.3")[0]
    row = next(r for r in read_csv_rows(ROOT / "results" / TIMING_REPORT / "matmul_cost.csv")
               if (r["format"], r["out_features"]) == (name, "6144"))
    digits = 1 if name == "float16_native" else 2
    assert f'{float(row["time_over_float32"]):.{digits}f}'.replace(".", ",") in prose
