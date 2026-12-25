"""Tên phương án và khuôn một dòng của ``ket_qua.csv``."""
from __future__ import annotations

from typing import Any

from src.core.config import Config


# Mỗi dòng của ``ket_qua.csv`` ghi rõ ``sai_so`` là thước đo nào ("none" với dòng chỉ có chi phí).
METRICS = ("weight_mse", "logits_l2", "delta_nll", "delta_ppl", "none")
_ALIASES = {"float16_storage": "float16", "bfloat16_storage": "bfloat16",
            "int4_group": "group128_quant_int4", "int8_group": "group128_quant_int8"}


def method_label(name: str, variant: str = "") -> str:
    """Tên chuẩn cho cột ``phuong_an``: ``<phương án>[/INT<b>][/<biến thể>]``, ví dụ ``minmax_int4`` → ``minmax/INT4``."""
    base = _ALIASES.get(name, name)
    for bits in (4, 8):
        if base.endswith(f"_int{bits}"):
            base = f"{base[:-5]}/INT{bits}"
    return f"{base}/{variant}" if variant else base


def result_row(config: Config, label: str, bai_toan: str, kich_co: Any, metric: str, sai_so: Any = "",
               thoi_gian_s: Any = "", bo_nho_byte: Any = "", note: str = "") -> dict[str, Any]:
    """Một dòng 7 cột của ``ket_qua.csv``; ``ghi_chu`` luôn mở đầu bằng người phụ trách và ``metric=<loại>``."""
    if metric not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}")
    return dict(phuong_an=label, bai_toan=bai_toan, kich_co=kich_co, sai_so=sai_so, thoi_gian_s=thoi_gian_s,
                bo_nho_byte=bo_nho_byte,
                ghi_chu=f"{config.owner_for(label)}; metric={metric}" + (f"; {note}" if note else ""))
