"""Các dự đoán E4–E14 viết trước có đúng trên khối giữ lại (tầng 3, 15, 24, hàng ở giữa) không?

Đầu vào: ``data/blocks_holdout``; lượt GPU ``data/saved_runs/holdout_gpu`` cho E5 và E13; ``data/lich_su`` cho E4, E15–E17.
Đầu ra: ``results/a3/holdout/*.csv`` và ``e8_threshold_curves.png``.
Phụ trách: TV1.
Chạy riêng: ``python scripts/run_all.py --config config.yaml --only holdout``

Luật chấm ghi trong ``report/du_doan_E4_E17.md`` trước khi đo: lưới 16 điểm, hai MSE lệch không quá ``tie_tolerance`` là hòa và lấy phân
vị lớn hơn, seed cố định. Mỗi phần trả các dòng chi tiết và một dòng phán quyết (``correct``, ``wrong``, ``untested``). E11 và E12 là
phép đo thời gian nên nằm ở ``cache_timing.py``; E4, E15–E17 nói về một phương án đã bỏ nên chỉ đọc lại phán quyết cũ.
"""
from __future__ import annotations

import numpy as np

from src.core.config import Config
from src.core.history import frozen_verdicts
from src.core.io import aligned, read_json, save_tables, verify_inventory
from src.core.scoring import best_percentile, verdict
from src.experiments.block_data import load_blocks
from src.experiments.blocks import block_curves
from src.experiments.rounding_bounds import U32, U64
from src.experiments.signal import sources_group
from src.quant.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.experiments.curve_bands import curve_bands, plot_bands
from src.gpu.gpu_holdout import gpu_tables


class Holdout:
    """Dữ liệu chung của các phần E6–E14: khối giữ lại, lưới phân vị và tiêu chí đúng/sai."""

    def __init__(self, config: Config) -> None:
        """Đọc khối giữ lại và tính đường cong của chúng một lần."""
        self.config = config
        self.settings = config["holdout"]
        self.criteria = self.settings["criteria"]
        self.tolerance = float(self.settings["tie_tolerance"])
        self.blocks = load_blocks(config, self.settings["blocks"])
        self.group = config["quantization"]["group_size"]
        self.analysis = config["analysis"]

    # ---- Phần A: nguồn sai số nào lớn hơn ----
    def curves(self):
        """Đường cong MSE của mọi khối trên lưới 16 điểm."""
        if not hasattr(self, "_curves"):
            self._curves = list(block_curves(self.config, self.blocks))
        return self._curves

    def minima(self, granularity: str, bits: int, rows=None) -> dict[str, dict]:
        """Cực tiểu của từng khối theo luật hòa, kèm dòng ở P100."""
        rows = rows if rows is not None else self.curves()
        out: dict[str, dict] = {}
        for meta, _ in self.blocks:
            subset = {r["percentile"]: r for r in rows
                      if (r["tensor"], r["granularity"], r["bits"]) == (meta["tensor"], granularity, bits)}
            p = best_percentile({k: r["mse_total"] for k, r in subset.items()}, self.tolerance)
            out[meta["tensor"]] = dict(best=subset[p], p100=subset[1.0],
                                       below=min((r for k, r in subset.items() if k < 1.0), key=lambda r: r["mse_total"]))
        return out

    def e8_round_share(self):
        """E8: Group128 INT4, phần làm tròn tại cực tiểu và mức lợi của phân vị tốt nhất dưới 100 so với P100."""
        c = self.criteria["e8"]
        rows = []
        for tensor, m in self.minima("group", 4).items():
            best, p100, below = m["best"], m["p100"], m["below"]
            rows.append(dict(tensor=tensor, best_percentile=best["percentile"],
                             round_share=best["mse_round"] / best["mse_total"],
                             mse_p100=p100["mse_total"], best_below_p100=below["mse_total"],
                             best_below_percentile=below["percentile"],
                             gain_over_p100=(p100["mse_total"] - below["mse_total"]) / p100["mse_total"]))
        share = sum(r["round_share"] >= c["round_share"] for r in rows)
        gain = sum(r["gain_over_p100"] >= c["gain"] for r in rows)
        holds = share >= c["round_blocks"] and gain >= c["gain_blocks"]
        return rows, dict(experiment="E8", owner="ThanhVien1",
                          prediction=f"Phần tròn ≥ {c['round_share']} ở ≥ {c['round_blocks']}/21 khối; "
                                     f"p < 100 tốt nhất thấp hơn P100 ≥ {c['gain']:.0%} ở ≥ {c['gain_blocks']}/21 khối",
                          measured=f"phần tròn ≥ {c['round_share']} ở {share}/{len(rows)}; "
                                   f"giảm ≥ {c['gain']:.0%} ở {gain}/{len(rows)}; trung vị phần tròn "
                                   f"{np.median([r['round_share'] for r in rows]):.3f}, mức giảm "
                                   f"{np.median([r['gain_over_p100'] for r in rows]):.4f}",
                          verdict=verdict(holds))

    def e9_skew(self):
        """E9: INT8, G = 128, tỉ số MSE bất đối xứng/đối xứng của từng nhóm theo tứ phân vị độ lệch của nhóm."""
        bits = self.settings["e9_bits"]
        skews, ratios, excluded = [], [], 0
        groups = []
        for meta, values in self.blocks:
            sym = np.asarray(quantize_groupwise_numpy(values, bits, self.group)[0].restored).reshape(-1, self.group)
            asym = np.asarray(quantize_groupwise_asym(values, bits, self.group)[0].restored).reshape(-1, self.group)
            w = values.reshape(-1, self.group)
            hi, lo = w.max(axis=1), w.min(axis=1)
            span = hi - lo
            skew = np.divide(np.abs(hi + lo), span, out=np.zeros_like(span), where=span > 0)
            mse_sym = np.mean((w - sym) ** 2, axis=1)
            mse_asym = np.mean((w - asym) ** 2, axis=1)
            groups.append((skew, span, mse_sym, mse_asym))
        skew = np.concatenate([g[0] for g in groups])
        span = np.concatenate([g[1] for g in groups])
        mse_sym = np.concatenate([g[2] for g in groups])
        mse_asym = np.concatenate([g[3] for g in groups])
        q1, q3 = np.quantile(skew, [0.25, 0.75])  # tứ phân vị cố định trên mọi nhóm trước khi dùng tới MSE
        valid = (span > 0) & (mse_sym > 0)
        excluded = int(np.count_nonzero(~valid))
        ratio = np.divide(mse_asym, mse_sym, out=np.full_like(mse_sym, np.nan), where=valid)
        low, high = ratio[(skew <= q1) & valid], ratio[(skew >= q3) & valid]
        gap = float(np.median(low) - np.median(high))
        rows = [dict(quartile=name, skew_bound=bound, groups=int(r.size), median_ratio=float(np.median(r)),
                     mean_ratio=float(np.mean(r)), excluded_groups=excluded) for name, bound, r in (("least_skewed", q1, low), ("most_skewed", q3, high))]
        return rows, dict(experiment="E9", owner="ThanhVien3",
                          prediction=f"median(R_low) − median(R_high) ≥ {self.criteria['e9_gap']} (INT8)",
                          measured=f"trung vị R_low {np.median(low):.4f}, R_high {np.median(high):.4f}, hiệu {gap:.4f}",
                          verdict=verdict(gap >= self.criteria["e9_gap"]))

    def e14_extra_points(self):
        """E14: thêm P99,9995 và P99,9999 vào lưới per-tensor có làm cực tiểu dời đi không?"""
        c = self.criteria["e14"]
        extra = self.settings["extra_percentiles"]
        grid = sorted(set(self.config["quantization"]["percentiles"] + self.config["a3"]["refinement_percentiles"]))
        rows = []
        for meta, values in self.blocks:
            magnitude = np.abs(values)
            for bits in self.config["quantization"]["bits"]:
                scores = {p: quantize_tensor(values, bits, float(np.quantile(magnitude, p))).breakdown.mse_total
                          for p in sorted(set(grid + extra))}
                before = best_percentile({p: scores[p] for p in grid}, self.tolerance)
                after = best_percentile(scores, self.tolerance)
                rows.append(dict(tensor=meta["tensor"], bits=bits, p_star_16=before, p_star_18=after,
                                 changed=before != after, mse_16=scores[before], mse_18=scores[after]))
        changed = {b: sum(r["changed"] for r in rows if r["bits"] == b) for b in self.config["quantization"]["bits"]}
        p100 = {(b, k): sum(r[k] == 1.0 for r in rows if r["bits"] == b) for b in self.config["quantization"]["bits"] for k in ("p_star_16", "p_star_18")}
        holds = changed[8] >= c["int8_min_changed"] and changed[4] <= c["int4_max_changed"]
        return rows, dict(experiment="E14", owner="ThanhVien2",
                          prediction=f"Thêm P99,9995 và P99,9999: cực tiểu đổi ở ≥ {c['int8_min_changed']}/21 khối INT8, ≤ {c['int4_max_changed']}/21 khối INT4",
                          measured=f"đổi ở INT8 {changed[8]}/21, INT4 {changed[4]}/21; khối chọn P100: INT8 {p100[(8, 'p_star_16')]} → "
                                   f"{p100[(8, 'p_star_18')]}, INT4 {p100[(4, 'p_star_16')]} → {p100[(4, 'p_star_18')]}",
                          verdict=verdict(holds))

    # ---- Phần B: cơ chế và công cụ đo ----
    def e6_cross_term(self):
        """E6: số hạng chéo kỳ vọng ``2·e_cᵀΣe_r`` của từng hàng, với Σ = (I + k·uuᵀ)/(1 + k/d), u = w/‖w‖."""
        s = self.settings["e6"]
        rows = []
        for meta, values in self.blocks:
            e_clip, e_round, _ = sources_group(values, 4, self.group, s["percentile"])
            w = values.reshape(meta["rows"], -1)
            for index, (wr, ec, er) in enumerate(zip(w, e_clip.reshape(w.shape), e_round.reshape(w.shape))):
                if not (np.any(ec != 0) and np.any(er != 0)):
                    continue
                d = wr.size
                u = wr / np.linalg.norm(wr)
                identity = 2 * float(ec @ er)
                directed = 2 * (float(ec @ er) + s["boost"] * float(ec @ u) * float(u @ er)) / (1 + s["boost"] / d)
                rows.append(dict(tensor=meta["tensor"], row=index, cross_sigma=directed, cross_identity=identity,
                                 ec_dot_u=float(ec @ u), u_dot_er=float(u @ er)))
        positive = sum(r["cross_sigma"] > 0 for r in rows)
        share = positive / len(rows)
        return rows, dict(experiment="E6", owner="ThanhVien2",
                          prediction=f"Hạng chéo 2·e_cᵀΣe_r > 0 ở ≥ {self.criteria['e6_share']:.0%} hàng hợp lệ",
                          measured=f"dương ở {positive}/{len(rows)} hàng ({share:.3f}); Σ = I: max abs(2·e_cᵀe_r) = "
                                   f"{max(abs(r['cross_identity']) for r in rows):.3g}",
                          verdict=verdict(share >= self.criteria["e6_share"]))

    def e7_dequant_bound(self):
        """E7: khôi phục FP32 ``(code - z)·fl32(scale)`` so với cận làm tròn; sau đó cố ý thêm lỗi 8 ULP để thử cận."""
        s = self.settings["e7"]
        rng = np.random.default_rng(s["seed"])
        codes, zeros, scales, formats = [], [], [], []
        for bits in self.config["quantization"]["bits"]:
            top = (1 << bits) - 1
            code = rng.integers(0, top + 1, s["samples_per_format"])
            zero = rng.integers(0, top + 1, s["samples_per_format"])
            while np.any(same := code == zero):  # bốc lại khi mã trùng zero-point
                code[same] = rng.integers(0, top + 1, int(same.sum()))
                zero[same] = rng.integers(0, top + 1, int(same.sum()))
            low, high = s["log2_scale"]
            codes.append(code), zeros.append(zero), scales.append(2.0 ** rng.uniform(low, high, code.size))
            formats += [f"INT{bits}"] * code.size
        q = np.concatenate(codes) - np.concatenate(zeros)  # hiệu số nguyên, chính xác
        s64 = np.concatenate(scales)
        s32 = s64.astype(np.float32)
        restored = q.astype(np.float32) * s32  # một phép nhân FP32
        exact_same_scale = q * s32.astype(np.float64)  # chính xác: không quá 9 + 24 bit có nghĩa
        reference64 = q * s64  # phép nhân FP64, làm tròn một lần

        def check(values):
            """Tỉ số lớn nhất giữa sai số đo được và cận."""
            same = np.abs(values.astype(np.float64) - exact_same_scale) > U32 * np.abs(exact_same_scale)
            bound64 = (2 * U32 + U32**2 + U64) * np.abs(reference64) / (1 - U64)
            original = np.abs(values.astype(np.float64) - reference64) > bound64
            return np.flatnonzero(same), np.flatnonzero(original)

        normal = bool(np.all(np.abs(restored) >= np.finfo(np.float32).tiny))
        before = check(restored)
        injected = restored.copy()
        target = 0
        for _ in range(s["ulps"]):  # dời ra xa 0, tức tăng |giá trị|
            injected[target] = np.nextafter(injected[target], np.float32(np.copysign(np.inf, injected[target])))
        after = check(injected)
        holds = normal and all(v.size == 0 for v in before) and all(v.tolist() == [target] for v in after)
        rows = [dict(check=name, samples=restored.size, all_normal=normal, violations_before=int(b.size),
                     flagged_after_injection=" ".join(map(str, a.tolist())), injected_index=target)
                for name, b, a in (("same FP32 scale, bound u32", before[0], after[0]),
                                   ("FP64 scale, bound 2u32 + u32² + u64", before[1], after[1]))]
        return rows, dict(experiment="E7", owner="ThanhVien1",
                          prediction="0 vi phạm trên 4.096 cặp số chuẩn; tiêm 8 ULP thì bộ kiểm đánh dấu đúng phần tử đó",
                          measured=f"vi phạm {before[0].size} và {before[1].size}; sau khi tiêm đánh dấu "
                                   f"{after[0].tolist()} và {after[1].tolist()}",
                          verdict=verdict(holds))

    def e10_cluster_coverage(self):
        """E10: độ phủ của bootstrap theo bản ghi và theo cụm khi 20 tài liệu mỗi cái bị chép ba lần."""
        s = self.settings["e10"]
        folder = self.config.path("snapshots") / self.config["analysis"]["coverage_snapshot"]
        verify_inventory(folder, read_json(folder / "manifest.json")["files"])
        evaluation = read_json(folder / "matrix.json")["evaluation"]
        first, second = (evaluation[name]["doc_stats"] for name in s["pair"])
        diff = np.array([b["nll"] - a["nll"] for a, b in zip(first, second, strict=True)])
        tokens = np.array([a["tokens"] for a in first], dtype=np.float64)
        truth = diff.sum() / tokens.sum()
        rng = np.random.default_rng(s["seed"])
        alpha = (1 - self.analysis["confidence"]) / 2
        hits = {"record": 0, "cluster": 0}
        for _ in range(s["simulations"]):
            docs = rng.choice(diff.size, s["clusters"], replace=False)
            records = np.repeat(docs, s["copies"])
            r_idx = records[rng.integers(0, records.size, (s["bootstrap"], records.size))]
            c_idx = np.repeat(docs[rng.integers(0, docs.size, (s["bootstrap"], docs.size))], s["copies"], axis=1)
            for name, idx in (("record", r_idx), ("cluster", c_idx)):
                stats = diff[idx].sum(axis=1) / tokens[idx].sum(axis=1)
                low, high = np.quantile(stats, [alpha, 1 - alpha])
                hits[name] += bool(low <= truth <= high)
        cover = {k: v / s["simulations"] for k, v in hits.items()}
        gap = cover["cluster"] - cover["record"]
        rows = [dict(bootstrap=k, simulations=s["simulations"], coverage=v, true_delta_nll=float(truth))
                for k, v in cover.items()]
        return rows, dict(experiment="E10", owner="ThanhVien3",
                          prediction=f"Độ phủ bootstrap cụm − độ phủ bootstrap bản ghi ≥ {self.criteria['e10_gap']}",
                          measured=f"bản ghi {cover['record']:.3f}, cụm {cover['cluster']:.3f}, hiệu {gap:.3f}",
                          verdict=verdict(gap >= self.criteria["e10_gap"]))

    def e5_e13_pending(self):
        """E5 và E13 là ``untested`` cho tới khi có lượt GPU."""
        return [dict(experiment=e, owner=o, prediction=p, measured="chưa có lượt GPU trong data/saved_runs", verdict="untested")
                for e, o, p in (("E5", "ThanhVien4", "k(P99,9)/k(P99,75) trong [5; 40], cận dưới CI ≥ 2"),
                                ("E13", "ThanhVien1, ThanhVien3", "R_8/R_all ≥ 1,05 ở P99,9; R_all(P100) < R_all(P99,9)"))]


def run_holdout(config: Config) -> dict[str, list[dict]]:
    """Bảng chi tiết của E6–E10, E14 và ``holdout_verdicts`` (mọi dự đoán E4–E17)."""
    study = Holdout(config)
    tables, verdicts = {}, []
    for name, method in (("e8_round_share", study.e8_round_share), ("e9_skew", study.e9_skew), ("e14_extra_points", study.e14_extra_points),
                         ("e6_cross_term", study.e6_cross_term), ("e7_dequant_bound", study.e7_dequant_bound),
                         ("e10_cluster_coverage", study.e10_cluster_coverage)):
        tables[name], row = method()
        verdicts.append(row)
    detail, gpu_verdicts = gpu_tables(config)
    tables.update(detail)
    verdicts += gpu_verdicts or study.e5_e13_pending()
    order = ["E4", "E8", "E9", "E14", "E15", "E16", "E17", "E5", "E6", "E7", "E10", "E13"]
    # E4, E15, E16, E17 nói về phương án đã bỏ: đọc phán quyết lưu trữ kèm commit.
    verdicts += frozen_verdicts(config, ("E4", "E15", "E16", "E17"))
    tables["holdout_verdicts"] = aligned(sorted(verdicts, key=lambda r: order.index(r["experiment"])))
    tables["holdout_sweep"] = study.curves()
    return tables


def holdout_minima(config: Config, blocks, sweep: list[dict]) -> list[dict]:
    """Phân vị có MSE tổng thấp nhất của từng khối, số bit và kiểu chia nhóm; hòa thì lấy phân vị lớn hơn."""
    tolerance, minima = float(config["holdout"]["tie_tolerance"]), []
    for meta, _ in blocks:
        for bits in config["quantization"]["bits"]:
            for granularity in ("tensor", "group", "group_asym"):
                rows = [r for r in sweep if (r["tensor"], r["bits"], r["granularity"]) == (meta["tensor"], bits, granularity)]
                best = best_percentile({r["percentile"]: r["mse_total"] for r in rows}, tolerance)
                minima.append(dict(tensor=meta["tensor"], bits=bits, granularity=granularity, percentile=best))
    return minima


def run(config: Config) -> dict[str, list[dict]]:
    """Ghi các bảng E5–E14 vào ``results/a3/holdout/`` và hình của E8."""
    folder = config.path("results") / "a3" / "holdout"
    tables = run_holdout(config)
    blocks = load_blocks(config, config["holdout"]["blocks"])
    # du_doan_E4_E17.md chia cho mean(w²), còn curve_bands chia cho bình phương của scale được đưa vào.
    scale = {meta["tensor"]: float(np.sqrt(np.mean(values**2))) for meta, values in blocks}
    tables["holdout_bands"] = list(curve_bands(tables["holdout_sweep"], scale))
    tables["holdout_minima"] = holdout_minima(config, blocks, tables["holdout_sweep"])
    save_tables(folder, tables)
    plot_bands(folder / "e8_threshold_curves.png", tables["holdout_bands"], tables["holdout_minima"], scale="mean(w²)")
    return {}
