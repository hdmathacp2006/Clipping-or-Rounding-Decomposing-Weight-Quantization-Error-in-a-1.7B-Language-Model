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
    """Hai dòng về mật độ ngoại lai: Group128 hay MinMax. Mật độ có CI chứa mức hòa vốn thì không thuộc dòng nào."""
    clear = lambda r, bound, sign: sign * (float(r[bound]) - float(r["break_even_share"])) > 0
    sparse = e.density[max(k for k, r in e.density.items() if clear(r, "saved_low", 1))]
    dense = e.density[min(k for k, r in e.density.items() if clear(r, "saved_high", -1))]
    return [
        (f'INT4, tối đa {vn(100 * float(sparse["groups_hit"]), ".0f")}% nhóm có trọng số 8σ', "Group128",
         f'MSE giảm {vn(100 * float(sparse["saved_share"]), ".0f")}% so với MinMax, cao hơn mức hòa vốn '
         f'{vn(100 * float(sparse["break_even_share"]), ".0f")}% (tổng hợp); 196/196 tensor Qwen: MinMax/Group128 ≥ '
         f'{vn(e.tensors["4"]["min_minmax_over_group"], ".1f")} lần', "+0,25 bit/trọng số"),
        (f'INT4, từ {vn(100 * float(dense["groups_hit"]), ".0f")}% nhóm có trọng số 8σ', "MinMax",
         f'Group128 chỉ còn giảm {vn(100 * float(dense["saved_share"]), ".0f")}% MSE, không bù được 0,25 bit (tổng hợp)',
         "Mất phần lợi nếu ngoại lai thưa đi")]


def off_centre_rows(e: Evidence) -> list[tuple]:
    """Hai dòng về độ lệch tâm d ở INT8: thêm zero-point hay không."""
    point = float(e.switch[("8", 0.0)]["switch_point"])
    below, above, centred, int8 = e.switch[("8", 0.04)], e.switch[("8", 0.05)], e.switch[("8", 0.0)], e.tensors["8"]
    span = "–".join(vn(int8[k], ".2f") for k in ("min_asym_over_sym", "max_asym_over_sym"))
    return [
        (f"INT8, độ lệch tâm d ≥ {vn(point, '.2f')}", "Group128Asym",
         f'{int8["asym_pays"]}/196 tensor: MSE Asym/đối xứng {span}; điểm đổi đo được: {below["blocks_paying_back"]}/21 '
         f'khối ở d = 0,04, {above["blocks_paying_back"]}/21 ở d = 0,05', f'+0,0625 bit/trọng số; {e.slower("group128_asym")}'),
        (f"INT8, d < {vn(point, '.2f')}", "Group128",
         f'Khối thật ép d = 0: Asym/đối xứng {vn(centred["median_ratio"], ".2f")}, đáng thêm bit ở '
         f'{centred["blocks_paying_back"]}/21 khối', "Mất phần lợi của Asym nếu đo sai d")]


def sinq_rows(e: Evidence) -> list[tuple]:
    """Ba dòng về SINQ128: có dữ liệu chạy thử, và hai trường hợp chỉ có trọng số (dấu của ρ − 1)."""
    ppl, pair, output = e.ppl, e.pair, e.output
    mse_higher = int(output["tensors"]) - int(output["mse_lower"])
    change = lambda key: (f'{vn(100 * float(e.reversal[key]["relative_change"]), "+.0f")}% '
                          f'(Δ MSE [{vn(e.reversal[key]["ci_low"], ".2g")}; {vn(e.reversal[key]["ci_high"], ".2g")}])')
    agree = sum((float(r["predicted_sinq_over_asym"]) < 1) == (float(r["sinq_over_asym"]) < 1) for r in e.tiles)
    return [
        ("INT4, mục tiêu là chất lượng mô hình, có dữ liệu chạy thử để đo sai số đầu ra", "SINQ128",
         f'PPL {vn(ppl["sinq128_int4"], ".2f")} so với {vn(ppl["group128_asym_int4"], ".2f")} của Asym, ΔNLL {vn(pair["delta_nll_per_token"], "+.3f")} '
         f'[{vn(pair["ci_low"], ".3f")}; {vn(pair["ci_high"], ".3f")}]; sai số đầu ra thấp hơn ở {output["output_lower"]}/{output["tensors"]} ma trận',
         f'Thêm một scale mỗi cột; {e.slower("sinq128")}'),
        ("Chỉ có trọng số; cột σ lớn cũng giữ cực trị của hàng: ρ < 1", "SINQ128",
         f'σ cột chênh 10 lần: MSE so với Asym {change(("column_ratio", 10.0, 0.0))}; dấu của ρ − 1 đúng ở {agree}/{len(e.tiles)} mảnh thật',
         "Như hàng trên"),
        ("Chỉ có trọng số; cực trị của hàng nằm ngoài các cột σ lớn: ρ > 1", "Group128Asym",
         f'Đỉnh 8σ ở cột σ nhỏ: MSE SINQ128 so với Asym {change(("spike", 4.0, 8.0))}',
         f'Có thể chọn sai: {output["output_lower_while_mse_higher"]}/{mse_higher} ma trận Qwen có MSE của SINQ128 cao hơn vẫn có sai số đầu ra thấp hơn')]


def threshold_rows(e: Evidence) -> list[tuple]:
    """Hai dòng về ngưỡng: P100 ở INT4 (theo mô hình) và INT8 (theo MSE)."""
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

    Các dòng về zero-point dùng 196 tensor đầy đủ và nhóm thật; dòng về ngoại lai và hai dòng của SINQ128 chỉ có trọng số
    dùng thí nghiệm nghịch, nơi mỗi lần chỉ một đặc tính thay đổi.
    """
    e = Evidence(results)
    rows = [*outlier_rows(e), *off_centre_rows(e), *sinq_rows(e), *threshold_rows(e)]
    links = ("switch_summary", "sinq_reversal", "tiles_methods", "mechanism_variants", "outlier_reversal_summary")
    return table("Bảng quyết định: đo đặc tính của trọng số, rồi chọn", "a3/tensor_decision_summary.csv",
                 ("Đặc tính đo được", "Chọn", "Bằng chứng", "Giá phải trả"), rows) + "".join(
        f" · [{name}.csv](../results/a3/{name}.csv)" for name in links) + (
        "\n\nρ chỉ dự báo MSE trọng số, không dự báo sai số đầu ra. ρ = mean(r²)·mean(t²)/mean(s²): bình phương bước của SINQ128 chia cho của Group128Asym; r, t là scale hàng và cột, s là "
        "scale của Asym. Tính ρ chỉ cần chạy bước cân bằng, không cần lượng tử.")
