"""Re-measuring on another machine must not break the pipeline, the main table or the report."""
import csv
from pathlib import Path

from src.experiments.complexity import cache_crossings
from src.experiments.timing_replay import TIMING_REPORT, replay_timing
from src.core.config import Config
from src.core.io import read_csv_rows, read_json, save_table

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
