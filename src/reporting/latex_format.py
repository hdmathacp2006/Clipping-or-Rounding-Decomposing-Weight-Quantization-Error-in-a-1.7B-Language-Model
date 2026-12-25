"""Cách viết số, khoảng và dòng bảng dùng chung cho mọi bảng LaTeX của báo cáo."""
from __future__ import annotations

METHODS = {"minmax": "MinMax", "group128_quant": "Group128", "group128_asym": "Group128Asym", "sinq128": "SINQ128"}
SPACE = r"\addlinespace"


def number(value, spec: str) -> str:
    """Số có dấu phẩy thập phân và dấu trừ đúng kiểu; số làm tròn về 0 thì không mang dấu trừ."""
    text = format(float(value), spec)
    return (text if float(text) else text.lstrip("-")).replace(".", ",").replace("-", "−")


def power(value, digits: int = 2) -> str:
    """``1,35·10⁻⁵`` ở chế độ toán; số 0 giữ nguyên là 0."""
    if float(value) == 0:
        return "0"
    mantissa, exponent = f"{float(value):.{digits}e}".split("e")
    return rf"${mantissa.replace('.', ',')}\cdot10^{{{int(exponent)}}}$"


def interval(row: dict, keys: tuple[str, str], spec: str) -> str:
    """Khoảng ``[thấp; cao]`` từ hai cột ``keys`` của ``row``."""
    return f"[{number(row[keys[0]], spec)}; {number(row[keys[1]], spec)}]"


def percentile(value) -> str:
    """``0.9975`` → ``P99,75``."""
    return f"P{100 * float(value):g}".replace(".", ",")


def lines(rows: list) -> str:
    """Ghép các dòng ô (hoặc lệnh giãn dòng) thành thân của ``tabular``."""
    return "\n".join(row if isinstance(row, str) else " & ".join(row) + r" \\" for row in rows) + "\n"
