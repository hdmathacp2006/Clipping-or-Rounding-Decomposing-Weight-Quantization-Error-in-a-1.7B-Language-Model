"""Danh sách mọi thí nghiệm của ``run_all.py``, theo đúng thứ tự chạy.

Mỗi thí nghiệm trả lời một câu hỏi, có một hàm ``run(config)`` tự ghi CSV và hình vào ``results/``. Muốn thêm thí nghiệm:
viết mô-đun trong ``src/experiments`` rồi thêm một mục vào ``EXPERIMENTS``. Thứ tự các dòng của ``ket_qua.csv`` nằm ở
``ROW_ORDER``, tách khỏi thứ tự chạy.
Phụ trách: TV1.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable

from src.core.config import Config
from src.reporting import result_rows as rows


@dataclass(frozen=True, slots=True)
class Experiment:
    """Một thí nghiệm chạy được riêng.

    ``module``: mô-đun có hàm ``run(config)``. ``needs``: các thí nghiệm phải có kết quả trước. ``seconds``: thời gian đo
    trên máy của nhóm. ``to_rows``: đổi giá trị trả về của ``run`` thành dòng của ``ket_qua.csv``; ``None`` nếu không góp dòng.
    """

    name: str
    question: str
    module: str
    owner: str
    seconds: int
    needs: tuple[str, ...] = ()
    to_rows: Callable[[Config, dict[str, Any]], list[dict]] | None = None

    def run(self, config: Config) -> list[dict]:
        """Chạy thí nghiệm và trả các dòng nó góp vào ``ket_qua.csv`` (rỗng nếu không góp)."""
        output = import_module(self.module).run(config)
        return self.to_rows(config, output) if self.to_rows else []


EXPERIMENTS: tuple[Experiment, ...] = (
    Experiment("fixture", "Trên mẫu k_proj, ngưỡng nào có MSE thấp nhất?", "src.experiments.fixture", "TV1", 4,
               to_rows=lambda c, o: rows.fixture_rows(c, o["methods"])),
    Experiment("outliers", "Ngoại lai dày đến đâu thì chia nhóm hết lợi?", "src.experiments.outliers", "TV4", 8),
    Experiment("blocks", "Ngưỡng tối ưu trên 21 khối 32 hàng nằm ở đâu?", "src.experiments.blocks", "TV4", 35, ("fixture",),
               lambda c, o: rows.block_rows(c, "21 blocks", o["curves"], o["minima"])),
    Experiment("rounding_bounds", "Khôi phục bằng FP32 lệch FP64 bao nhiêu, có vượt cận không?", "src.experiments.rounding_bounds", "TV1", 13),
    Experiment("group_size", "Đổi cỡ nhóm G thì MSE và số bit đổi thế nào?", "src.experiments.group_size", "TV4", 5),
    Experiment("signal", "Sai số cắt có làm đầu ra co về 0 không?", "src.experiments.signal", "TV2", 4),
    Experiment("switch_point", "Độ lệch tâm d bao nhiêu thì zero-point đáng thêm bit?", "src.experiments.switch_point", "TV2", 8),
    Experiment("tiles", "Kết quả chính: ngưỡng tối ưu của bốn phương án trên 21 mảnh đủ hàng", "src.experiments.tiles", "TV3", 90,
               to_rows=lambda c, o: rows.block_rows(c, "21 tiles", o["curves"], o["minima"])),
    Experiment("sinq_balance", "Cân bằng hàng và cột làm MSE giảm ở mảnh nào?", "src.experiments.sinq_balance", "TV3", 20,
               to_rows=lambda c, o: rows.tile_rows(c, o["trace"])),
    Experiment("worked_example", "Cùng một ma trận 4×4, bốn phương án cho ra số nào?", "src.experiments.worked_example", "TV3", 1),
    Experiment("sinq_reversal", "Khi nào SINQ128 thua Group128Asym?", "src.experiments.sinq_reversal", "TV3", 25,
               to_rows=lambda c, o: rows.balance_rows(c, o["summary"])),
    Experiment("reversal_controls", "Đặc tính nào làm SINQ128 và Group128 thua, điểm chuyển ở đâu?", "src.experiments.reversal_controls",
               "TV3", 15),
    Experiment("holdout", "Dự đoán E5–E14 trên khối giữ lại đúng hay sai?", "src.experiments.holdout", "TV1", 11),
    Experiment("complexity", "Thời gian và bộ nhớ tăng theo N với bậc nào?", "src.experiments.complexity", "TV3", 127,
               to_rows=lambda c, o: rows.complexity_rows(c, o["summary"])),
    Experiment("coverage", "CI 95% bootstrap phủ giá trị đúng bao nhiêu phần trăm?", "src.experiments.coverage", "TV3", 3),
    Experiment("decode", "Giải lượng tử và nhân ma trận tốn bao nhiêu?", "src.experiments.decode_cost", "TV4", 8,
               to_rows=lambda c, o: rows.decode_rows(c, o["dequant"], o["matmul"])),
    Experiment("timing", "Thời gian CPU mà báo cáo trích: E11, E12, đối chứng chép bộ nhớ, số vòng K, vì sao độ dốc lệch khỏi 1 (phát lại)", "src.experiments.cache_timing", "TV3", 1,
               to_rows=lambda c, o: rows.decode_share_rows(c, o["decode_share"])),
    Experiment("gpu_matrix", "PPL của mọi cấu hình là bao nhiêu? (phát lại lượt GPU)", "src.reporting.snapshots", "TV1", 1,
               to_rows=lambda c, o: o["rows"]),
    Experiment("gpu_sources", "Riêng cắt hoặc riêng làm tròn làm hại mô hình bao nhiêu? (phát lại)", "src.gpu.decompose", "TV2", 1,
               to_rows=lambda c, o: rows.source_rows(c, o["harm"])),
    Experiment("gpu_mechanism", "Vì sao P99,9 hại hơn P100 dù MSE thấp hơn? (phát lại)", "src.predictions.mechanism", "TV4", 1,
               to_rows=lambda c, o: rows.threshold_rows(c, o["variants"], o["tokens"])),
    Experiment("threshold_choice", "Cần bao nhiêu tài liệu để chọn đúng ngưỡng cho mô hình?", "src.experiments.threshold_choice", "TV4", 1),
    Experiment("gpu_limits", "Tám lưới khác, ngưỡng chọn ngoài tập test, chấm dự đoán H1–H9 (phát lại)",
               "src.predictions.limits", "TV3", 5, to_rows=lambda c, o: rows.limits_rows(c, o["scores"], o["grids"])),
    Experiment("gpu_deployment", "INT4 chạy thật có giữ PPL, có nhanh hơn không; NLL nhạy với sai số nào? (phát lại)",
               "src.predictions.deployment", "TV4", 1, ("gpu_matrix", "gpu_sources", "gpu_mechanism"),
               lambda c, o: rows.kernel_rows(c, o["quality"], o["speed"])),
    Experiment("gpu_four_methods", "Bốn phương án ở cùng ngưỡng, cùng phép tách nguồn, cùng tám lưới; định dạng nào chạy nhanh? (phát lại)",
               "src.predictions.four_methods", "TV3", 4, to_rows=rows.four_method_rows),
    Experiment("interval_checks", "CI của từng phép so có phủ đủ 95% không, và có thiếu nguồn dao động nào không?",
               "src.predictions.interval_checks", "TV3", 15, ("gpu_four_methods",)),
    Experiment("budget", "Còn một phần mười ngân sách GPU thì bỏ gì?", "src.experiments.budget", "TV1", 1, ("gpu_matrix",)),
    Experiment("k_rule", "Chọn ngưỡng theo k đo trên mô hình thì được ngưỡng nào?", "src.experiments.k_rule", "TV2", 1,
               ("blocks", "gpu_sources")),
    Experiment("predictions", "Dự đoán tuần 8, E1–E3 và S1–S6 đúng hay sai?", "src.predictions.score_all", "TV1", 1,
               ("fixture", "outliers", "blocks", "tiles", "sinq_balance", "sinq_reversal", "gpu_matrix", "gpu_sources")),
    Experiment("report_tables", "Dựng bang_bao_cao.md từ mọi CSV", "src.reporting.report_tables", "TV1", 1,
               ("fixture", "outliers", "rounding_bounds", "group_size", "signal", "switch_point", "tiles", "sinq_balance",
                "sinq_reversal", "reversal_controls", "holdout", "coverage", "timing", "gpu_mechanism", "gpu_limits", "gpu_deployment", "gpu_four_methods", "interval_checks", "threshold_choice", "budget", "k_rule",
                "predictions")),
)

ROW_ORDER = ("fixture", "complexity", "decode", "sinq_balance", "sinq_reversal", "timing", "tiles", "blocks", "gpu_matrix",
             "gpu_mechanism", "gpu_sources", "gpu_limits", "gpu_deployment", "gpu_four_methods")


def by_name() -> dict[str, Experiment]:
    """Tên → thí nghiệm, giữ thứ tự chạy."""
    return {e.name: e for e in EXPERIMENTS}


def with_needs(names: list[str], done: set[str]) -> list[str]:
    """Các thí nghiệm phải chạy cho ``names``: chính chúng, cộng những thứ chúng cần mà ``done`` chưa có; theo thứ tự chạy."""
    known, chosen = by_name(), set()

    def visit(name: str) -> None:
        """Thêm ``name`` sau khi đã thêm các điều kiện còn thiếu của nó."""
        for need in known[name].needs:
            if need not in done and need not in chosen:
                visit(need)
        chosen.add(name)

    for name in names:
        if name not in known:
            raise ValueError(f"Không có thí nghiệm {name!r}. Các tên hợp lệ: {', '.join(known)}")
        visit(name)
    return [name for name in known if name in chosen]
