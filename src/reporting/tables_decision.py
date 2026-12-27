"""Bảng quyết định của báo cáo: đo đặc tính của trọng số, rồi chọn phương án và ngưỡng."""
from __future__ import annotations

from pathlib import Path

from src.core.io import read_csv_rows
from src.reporting.table_format import model_folder, table, vn


class Evidence:
    """Các số đã đo mà bảng quyết định trích, đọc một lần từ ``results/``."""

    def __init__(self, results: Path) -> None:
        """Đọc các CSV và báo lỗi nếu kết luận của bảng không còn đúng với số đo."""
        a3, model = results / "a3", model_folder(results)
        rows = lambda name: read_csv_rows(a3 / f"{name}.csv")
        self.tensors = {r["bits"]: r for r in rows("tensor_decision_summary")}
        self.switch = {(r["bits"], float(r["off_centre"])): r for r in rows("switch_summary")}
        self.decode = {r["method"]: r for r in read_csv_rows(results / "tv3/report_run/decode_cost.csv")}
        self.curve = {r["variant"]: r for r in rows("mechanism_variants") if r["kind"] == "full"}
        self.even = {r["severity"]: r for r in rows("outlier_break_even")}
        self.worst_tile = max(float(r["groups_hit"]) for r in rows("tiles_outlier_groups"))
        self.power = {r["input_power"]: r for r in rows("input_power")}
        self.density = {float(r["p_times_group"]): r for r in rows("outlier_reversal_summary")
                        if (r["group_size"], r["severity"], r["method"]) == ("128", "8", "group128_quant")}
        self.reversal = {(r["axis"], float(r["column_ratio"]), float(r["amplitude"])): r for r in rows("sinq_reversal")}
        self.tiles = [r for r in rows("tiles_methods") if r["bits"] == "4"]
        self.summary = {(r["bits"], r["granularity"]): r for r in rows("tiles_summary")}
        self.output = next(r for r in rows("sinq_output_summary") if (r["bits"], r["projection"]) == ("4", "all"))
        self.ppl = {r["method"]: float(r["ppl"]) for r in read_csv_rows(model / "format_comparison.csv")}
        self.pair = next(r for r in read_csv_rows(model / "paired_ci.csv")
                         if (r["first"], r["second"]) == ("group128_asym_int4", "sinq128_int4"))
        self.clipped = next(r for r in rows("source_harm") if r["variant"] == "sinq128_p9975_int4_full")
        self.check()

    def check(self) -> None:
        """Bảng khuyên dùng SINQ128 và P100 ở INT4: hai điều đó phải còn đúng trên mô hình."""
        ppl = self.ppl
        best = min((n for n in ppl if n.endswith("_int4")), key=ppl.get)
        if best != "sinq128_int4" or float(self.clipped["ppl"]) <= ppl["sinq128_int4"]:
            raise ValueError("The model-level evidence behind the decision table changed; revise its rows")
        if min(self.curve, key=lambda k: float(self.curve[k]["dnll"])) != "p100_full":
            raise ValueError("The evidence behind the decision table changed; revise its rows")

    def slower(self, method: str) -> str:
        """Câu chi phí giải lượng tử INT4 của ``method`` so với Group128, kèm CI."""
        if method not in self.decode:
            return "chi phí giải lượng tử chưa đo"
        r = self.decode[method]
        return (f'giải lượng tử INT4 chậm {vn(r["time_over_symmetric"], ".2f")} lần Group128 '
                f'[{vn(r["ratio_low"], ".2f")}; {vn(r["ratio_high"], ".2f")}]')


def outlier_rows(e: Evidence) -> list[tuple]:
    """Bước 1, chia nhóm hay không: điểm hòa vốn theo độ cao ngoại lai, và mật độ đầu tiên có CI nằm hẳn dưới mức hòa vốn."""
    dense = e.density[min(k for k, r in e.density.items() if float(r["saved_high"]) < float(r["break_even_share"]))]
    share = lambda severity: vn(100 * float(e.even[severity]["groups_at_break_even"]), ".0f")
    return [
        (f'Dưới {share("8")}% nhóm có trọng số vượt 8σ ({share("16")}–{share("24")}% nếu ngoại lai cao 16–24σ)', "Chia nhóm",
         f'21 mảnh Qwen: nhiều nhất {vn(100 * e.worst_tile, ".1f")}% nhóm; 196/196 tensor Qwen: MinMax/Group128 ≥ '
         f'{vn(e.tensors["4"]["min_minmax_over_group"], ".1f")} lần', "+0,25 bit/trọng số"),
        ("Nhiều hơn mức đó", "MinMax",
         f'Ở {vn(100 * float(dense["groups_hit"]), ".0f")}% nhóm, Group128 chỉ còn giảm {vn(100 * float(dense["saved_share"]), ".0f")}% MSE, '
         "không bù được 0,25 bit (tổng hợp)", "Mất phần lợi nếu ngoại lai thưa đi")]


def off_centre_rows(e: Evidence) -> list[tuple]:
    """Bước 2, thêm zero-point hay không: độ lệch tâm d ở hai số bit."""
    point = float(e.switch[("8", 0.0)]["switch_point"])
    first = min(d for (bits, d), r in e.switch.items() if bits == "4" and r["blocks_paying_back"] == r["blocks"])
    span = lambda bits: "–".join(vn(e.tensors[bits][k], ".2f") for k in ("min_asym_over_sym", "max_asym_over_sym"))
    paid = lambda bits: f'{e.switch[(bits, 0.0)]["blocks_paying_back"]}/21 khối INT{bits}'
    return [
        (f"Đã chia nhóm, d ≥ {vn(point, '.2f')} ở INT8 hoặc d ≥ {vn(first, '.2f')} ở INT4", "Group128Asym",
         f'{e.tensors["8"]["asym_pays"]}/196 tensor: MSE Asym/đối xứng {span("8")} ở INT8, {span("4")} ở INT4; điểm đổi đo được ở INT8: '
         f'{e.switch[("8", 0.04)]["blocks_paying_back"]}/21 khối ở d = 0,04, {e.switch[("8", 0.05)]["blocks_paying_back"]}/21 ở d = 0,05',
         f'+0,0625 bit/trọng số; {e.slower("group128_asym")}'),
        ("Đã chia nhóm, d nhỏ hơn mức đó", "Group128", f'Khối thật ép d = 0: chỉ đáng thêm bit ở {paid("8")}, {paid("4")}',
         "Mất phần lợi của Asym nếu đo sai d")]


def sinq_rows(e: Evidence) -> list[tuple]:
    """Bước 3, cân bằng hay không: hai dòng theo sai số đầu ra, một dòng khi mục tiêu chỉ là MSE."""
    ppl, pair, output = e.ppl, e.pair, e.output
    mse_higher = int(output["tensors"]) - int(output["mse_lower"])
    change = lambda key: (f'{vn(100 * float(e.reversal[key]["relative_change"]), "+.0f")}% '
                          f'(Δ MSE [{vn(e.reversal[key]["ci_low"], ".2g")}; {vn(e.reversal[key]["ci_high"], ".2g")}])')
    agree = sum((float(r["predicted_sinq_over_asym"]) < 1) == (float(r["sinq_over_asym"]) < 1) for r in e.tiles)
    against = e.power["2"]
    return [
        ("INT4, ρ_v < 1 hoặc đo thấy sai số đầu ra thấp hơn", "SINQ128",
         f'PPL {vn(ppl["sinq128_int4"], ".2f")} so với {vn(ppl["group128_asym_int4"], ".2f")} của Asym, ΔNLL {vn(pair["delta_nll_per_token"], "+.3f")} '
         f'[{vn(pair["ci_low"], ".3f")}; {vn(pair["ci_high"], ".3f")}]; sai số đầu ra thấp hơn ở {output["output_lower"]}/{output["tensors"]} ma trận',
         f'Thêm một scale mỗi cột; {e.slower("sinq128")}'),
        ("INT4, cột trọng số lớn nhận đầu vào lớn: ρ_v > 1", "Group128Asym",
         f'Đặt v_j = t_j²: SINQ128 kém hơn ở {against["sinq_higher"]}/{against["tiles"]} mảnh thật', "Phải chạy mô hình để có v_j"),
        ("INT4, chỉ cần MSE trọng số nhỏ", "SINQ128 nếu ρ < 1, Group128Asym nếu ρ > 1",
         f'Dấu của ρ − 1 đúng ở {agree}/{len(e.tiles)} mảnh thật; σ cột chênh 10 lần: {change(("column_ratio", 10.0, 0.0))}; '
         f'đỉnh 8σ ở cột σ nhỏ: {change(("spike", 4.0, 8.0))}',
         f'Không dùng để chọn cho mô hình: {output["output_lower_while_mse_higher"]}/{mse_higher} ma trận Qwen có MSE của SINQ128 cao hơn vẫn có sai số đầu ra thấp hơn')]


def threshold_rows(e: Evidence) -> list[tuple]:
    """Bước 4, hai dòng về ngưỡng: P100 ở INT4 (theo mô hình) và INT8 (theo MSE)."""
    nearest = min((r for k, r in e.curve.items() if k != "p100_full"), key=lambda r: float(r["dnll"]))
    name = nearest["variant"].removesuffix("_full").upper().replace(".", ",")
    gain = max(float(e.summary[("8", g)]["median_gain_over_p100"]) for g in ("group", "group_asym", "sinq"))
    return [
        ("INT4 theo nhóm, chọn ngưỡng cho mô hình", "P100 (không cắt)",
         f'SINQ128: PPL {vn(e.clipped["ppl"], ".2f")} ở P99,75 so với {vn(e.ppl["sinq128_int4"], ".2f")} ở P100. Group128: ΔNLL thấp nhất trong 6 ngưỡng; ngưỡng gần nhất, {name}, thêm '
         f'{vn(nearest["gap_to_p100"], "+.3f")} [{vn(nearest["gap_low"], ".3f")}; {vn(nearest["gap_high"], ".3f")}]', "MSE trọng số cao hơn"),
        ("INT8 theo nhóm", "P100 (không cắt)",
         f'Ngưỡng tốt nhất chỉ giảm {vn(100 * gain, ".2f")}% '
         "MSE (trung vị 21 mảnh)", "—")]


def decision_table(results: Path) -> str:
    """Bảng "đo đặc tính X → chọn Y → bằng chứng Z → giá phải trả", tính từ các CSV.

    Đọc lần lượt bốn bước: chia nhóm, zero-point, cân bằng, ngưỡng. Các dòng về zero-point dùng 196 tensor đầy đủ và nhóm thật; dòng về ngoại lai và hai dòng của SINQ128 chỉ có trọng số
    dùng thí nghiệm nghịch, nơi mỗi lần chỉ một đặc tính thay đổi.
    """
    e = Evidence(results)
    rows = [*outlier_rows(e), *off_centre_rows(e), *sinq_rows(e), *threshold_rows(e)]
    links = ("switch_summary", "sinq_reversal", "tiles_methods", "mechanism_variants", "outlier_reversal_summary",
             "outlier_break_even", "tiles_outlier_groups", "input_power")
    return table("Bảng quyết định: đo đặc tính của trọng số, rồi chọn", "a3/tensor_decision_summary.csv",
                 ("Đặc tính đo được", "Chọn", "Bằng chứng", "Giá phải trả"), rows) + "".join(
        f" · [{name}.csv](../results/a3/{name}.csv)" for name in links) + (
        "\n\nρ chỉ dự báo MSE trọng số, không dự báo sai số đầu ra. ρ = mean(r²)·mean(t²)/mean(s²): bình phương bước của SINQ128 chia cho của Group128Asym; r, t là scale hàng và cột, s là "
        "scale của Asym. Tính ρ chỉ cần chạy bước cân bằng, không cần lượng tử. ρ_v thay mean(t²) bằng trung bình của t² theo trọng số v_j, năng lượng đầu vào của cột j.")
