"""Các bảng phán quyết: dự đoán, số đo được, đúng hay sai."""
from __future__ import annotations

from pathlib import Path

from src.core.io import read_csv_rows
from src.reporting.table_format import OWNER, VERDICT, table


def sinq_verdicts_table(results: Path) -> str:
    """Phán quyết S1–S6 của SINQ128."""
    rows = [(r["experiment"], r["prediction"], r["measured"], VERDICT[r["verdict"]]) for r in read_csv_rows(results / "a3/sinq_verdicts.csv")]
    return table("Dự đoán S1–S6 (du_doan_sinq.md, AI viết)", "a3/sinq_verdicts.csv", ("Mã", "Dự đoán", "Đo được", "Kết quả"), rows)


def week8_table(results: Path) -> str:
    """Bảy dự đoán commit ở tuần 8 (``report/du_doan.md``), trước khi có số liệu."""
    rows = [(r["prediction"], r["statement"], r["measured"].replace("|", "/"), VERDICT.get(r["verdict"], r["verdict"]))
            for r in read_csv_rows(results / "a3/week8_verdicts.csv")]
    return table("Đối chiếu 7 dự đoán tuần 8 (du_doan.md)", "a3/week8_verdicts.csv", ("Mã", "Dự đoán", "Đo được", "Kết quả"), rows)


def p999_verdicts_table(results: Path) -> str:
    """Phán quyết P1–P7 của nghiên cứu P99,9."""
    rows = [(r["prediction"], r["statement"], r["measured"].replace("|", "/"), r["verdict"].replace("Sai", "**Sai**"))
            for r in read_csv_rows(results / "a3/mechanism_verdicts.csv")]
    return table("Dự đoán P1–P7 và Q1–Q4 (giao_thuc_P999.md, AI viết)", "a3/mechanism_verdicts.csv",
                 ("Mã", "Dự đoán", "Đo được", "Kết quả"), rows)


def predictions_table(results: Path) -> str:
    """Phán quyết E4–E17 của ``report/du_doan_E4_E17.md``."""
    rows = []
    for path in (results / "a3/holdout/holdout_verdicts.csv", results / "tv3/report_run/timing_verdicts.csv"):
        if path.exists():
            rows += read_csv_rows(path)
    order = ["E4", "E8", "E9", "E14", "E15", "E16", "E17", "E5", "E6", "E7", "E10", "E11", "E12", "E13"]
    rows.sort(key=lambda r: order.index(r["experiment"]))
    # Phán quyết thời gian đổi giữa các lượt đã lưu thì coi là không kết luận được.
    runs = results / "tv3/report_run/timing_verdicts_all_runs.csv"
    seen: dict[str, set] = {}
    for r in read_csv_rows(runs) if runs.exists() else []:
        seen.setdefault(r["experiment"], set()).add(r["verdict"])
    body = [(f'{r["experiment"]} ({", ".join(OWNER.get(o.strip(), o.strip()) for o in r["owner"].split(","))})',
             r["prediction"], r["measured"].replace("|", "/"),
             "Không kết luận" if len(seen.get(r["experiment"], ())) > 1 else VERDICT[r["verdict"]])
            for r in rows if r["verdict"] != "correct" or len(seen.get(r["experiment"], ())) > 1]
    return table("Các dự đoán E4–E17 không đúng (du_doan_E4_E17.md)", "a3/holdout/holdout_verdicts.csv",
                 ("Mã (người dự đoán)", "Dự đoán", "Đo được", "Kết quả"), body)
