"""Experiments E4-E17 of ``report/du_doan_E4_E17.md`` on the held-out block set (layers 3, 15, 24, middle rows).

Every study follows the protocol written in the prediction file before the run: same 16-point grid,
same tie tolerance (two MSEs within ``tie_tolerance`` of the larger one are equal, ties go to the larger
percentile), same seeds. Each study returns its detail rows and one verdict row
``(experiment, owner, prediction, measured, verdict)`` where ``verdict`` is ``correct``, ``wrong``,
``insufficient`` (fewer blocks than ``min_branch_blocks``) or ``untested``.

E5 and E13 need the GPU (``scripts/run_modal.py::holdout``); E11 and E12 are timings and are written
apart from the deterministic tables (``run_timing``).
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import perf_counter

import numpy as np

from src.block_studies import _sources_group, fit_off_centre_threshold, group_off_centre, posthoc_choice, table_choice
from src.blocks import block_curves, block_traits, load_blocks
from src.config import Config
from src.io import aligned, read_json, sha256_file, verify_inventory
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor
from src.strategies import ThresholdRequest, build_all_strategies
from src.uncertainty import interval

U32 = 2.0**-24
U64 = 2.0**-53


def verdict(holds: bool) -> str:
    return "correct" if holds else "wrong"


def tied(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= tolerance * max(abs(a), abs(b))


def best_percentile(scores: dict[float, float], tolerance: float) -> float:
    """Grid minimum; among MSEs tied with the minimum the larger percentile wins."""
    low = min(scores.values())
    return max(p for p, v in scores.items() if tied(v, low, tolerance))


def winners(mse: dict[str, float], tolerance: float) -> set[str]:
    low = min(mse.values())
    return {name for name, v in mse.items() if tied(v, low, tolerance)}


def rank(values: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank), as used by Spearman's coefficient."""
    order = np.argsort(values, kind="mergesort")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    ordered = values[order]
    first = np.r_[True, ordered[1:] != ordered[:-1]]
    dense = first.cumsum()[inverse]
    edges = np.r_[np.nonzero(first)[0], values.size]
    return 0.5 * (edges[dense] + edges[dense - 1] + 1)


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


class Holdout:
    """Shared state of the CPU studies: held-out blocks, grid, strategies and criteria."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.settings = config["holdout"]
        self.criteria = self.settings["criteria"]
        self.tolerance = float(self.settings["tie_tolerance"])
        self.blocks = load_blocks(config, self.settings["blocks"])
        self.strategies = build_all_strategies(config["quantization"])
        self.group = config["quantization"]["group_size"]
        self.analysis = config["analysis"]

    # ---- Part A: which method wins, which error source dominates -------------------------------------
    def e4_decision_table(self):
        """Apply the decision table to the held-out blocks (INT4, G = 128) and check the 8σ branch."""
        c = self.criteria
        bits = self.config["a3"]["decision_bits"]
        overhead = {"minmax": 0.0, "aciq_laplace": 0.0, "group128_quant": self.settings["scale_bits"] / self.group,
                    "group128_asym": (self.settings["scale_bits"] + self.settings["zero_point_bits"]) / self.group}
        traits = {t["tensor"]: t for t in block_traits(self.config, self.blocks)}
        rows = []
        for meta, values in self.blocks:
            mse = {name: s.quantize(ThresholdRequest(values, bits)).breakdown.mse_total
                   for name, s in self.strategies.items()}
            best = winners(mse, self.tolerance)
            t = traits[meta["tensor"]]
            choice = table_choice(t["block_max_abs_over_sigma"], t["pG_ge_4sigma"], self.config["a3"]["decision_rule"])
            asym_bits = bits + overhead["group128_asym"]
            # Pareto on (MSE, stored bits per weight): no other method as good on both and better on one.
            dominated = any(bits + overhead[n] <= asym_bits and mse[n] <= mse["group128_asym"]
                            and (bits + overhead[n] < asym_bits or mse[n] < mse["group128_asym"])
                            for n in mse if n != "group128_asym")
            rows.append(dict(tensor=meta["tensor"], projection=meta["projection"], bits=bits, n=values.size,
                             max_abs_over_sigma=t["block_max_abs_over_sigma"], pG_ge_4sigma=t["pG_ge_4sigma"],
                             table_choice=choice, in_domain=choice in mse, measured_winners="+".join(sorted(best)),
                             match=choice in best, asym_best=("group128_asym" in best),
                             asym_on_pareto=not dominated,
                             **{f"mse_{n}": v for n, v in mse.items()},
                             **{f"bits_per_weight_{n}": bits + o for n, o in overhead.items()}))
        chosen = [r for r in rows if r["in_domain"]]
        correct = sum(r["match"] for r in chosen)
        num, den = c["e4"]["correct"]
        branch = [r for r in rows if r["max_abs_over_sigma"] >= c["e4"]["branch_sigma"]]
        asym = sum(r["asym_best"] for r in branch)
        first = verdict(correct * den >= num * len(chosen)) if chosen else "insufficient"
        if len(branch) < c["min_branch_blocks"]:
            second = "insufficient"
        else:
            second = verdict(asym > c["e4"]["asym_share_above"] * len(branch))
        combined = "wrong" if "wrong" in (first, second) else "insufficient" if "insufficient" in (first, second) else "correct"
        table_sha = sha256_file(self.config.path("results") / "a3" / "decision_table.csv")
        measured = (f"bảng đúng {correct}/{len(chosen)} ({len(rows) - len(chosen)} khối ngoài miền); "
                    f"≥ {c['e4']['branch_sigma']}σ: Asym thấp nhất {asym}/{len(branch)}; Asym trên biên Pareto "
                    f"{sum(r['asym_on_pareto'] for r in rows)}/{len(rows)}")
        return rows, dict(experiment="E4", owner="ThanhVien4, ThanhVien2",
                          prediction="Bảng chọn đúng ≥ 2/3 khối có phương án; nhánh ≥ 8σ: Asym thấp nhất ở > 1/2 khối",
                          measured=measured, verdict=combined, part_1=first, part_2=second, decision_table_sha256=table_sha)

    def curves(self):
        if not hasattr(self, "_curves"):
            self._curves = list(block_curves(self.config, self.blocks))
        return self._curves

    def minima(self, granularity: str, bits: int, rows=None) -> dict[str, dict]:
        """Per-tensor grid minimum with the tie rule, plus the row at P100."""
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
        """Group128 INT4: rounding share at the minimum and gain of the best p < 100 over P100."""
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
        """INT8, G = 128: R = MSE_asym/MSE_sym per group, by quartile of the group skew."""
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
        q1, q3 = np.quantile(skew, [0.25, 0.75])  # quartiles fixed on every group before any MSE is used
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
        """Per-tensor grid: does adding P99.9995 and P99.9999 move the minimum?"""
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

    def per_tensor_pair(self):
        """MinMax and ACIQ MSE on every held-out block at INT4 and INT8."""
        rows = []
        for meta, values in self.blocks:
            sigma = float(values.std())
            for bits in self.config["quantization"]["bits"]:
                request = ThresholdRequest(values, bits)
                minmax = self.strategies["minmax"].quantize(request).breakdown
                aciq = self.strategies["aciq_laplace"].quantize(request).breakdown
                rows.append(dict(tensor=meta["tensor"], bits=bits, max_abs_over_sigma=float(np.abs(values).max()) / sigma,
                                 mse_minmax=minmax.mse_total, mse_aciq=aciq.mse_total, aciq_clip_fraction=aciq.clip_fraction,
                                 minmax_over_aciq=minmax.mse_total / aciq.mse_total,
                                 winner="tie" if tied(minmax.mse_total, aciq.mse_total, self.tolerance)
                                 else "minmax" if minmax.mse_total < aciq.mse_total else "aciq_laplace"))
        return rows

    def e15_bits(self, pair):
        c = self.criteria["e15"]
        minmax8 = sum(r["winner"] == "minmax" for r in pair if r["bits"] == 8)
        aciq4 = sum(r["winner"] == "aciq_laplace" for r in pair if r["bits"] == 4)
        holds = minmax8 >= c["int8_minmax_blocks"] and aciq4 >= c["int4_aciq_blocks"]
        return dict(experiment="E15", owner="ThanhVien1",
                    prediction=f"Per-tensor INT8: MinMax thấp hơn ACIQ ở ≥ {c['int8_minmax_blocks']}/21 khối; INT4: ACIQ thấp hơn ở ≥ {c['int4_aciq_blocks']}/21",
                    measured=f"INT8: MinMax thấp hơn ở {minmax8}/21; INT4: ACIQ thấp hơn ở {aciq4}/21",
                    verdict=verdict(holds))

    def e16_spearman(self, pair):
        rows = [r for r in pair if r["bits"] == 4]
        x = np.array([r["max_abs_over_sigma"] for r in rows])
        y = np.array([r["minmax_over_aciq"] for r in rows])
        rho = spearman(x, y)
        rng = np.random.default_rng(self.analysis["bootstrap_seed"])
        idx = rng.integers(0, x.size, size=(self.analysis["bootstrap_samples"], x.size))
        draws = np.array([spearman(x[i], y[i]) for i in idx])
        alpha = (1 - self.analysis["confidence"]) / 2
        low, high = np.nanquantile(draws, [alpha, 1 - alpha])
        holds = rho >= self.criteria["e16_spearman"] and low > 0
        return dict(experiment="E16", owner="ThanhVien2",
                    prediction=f"Spearman(max/σ, MSE_MinMax/MSE_ACIQ) ≥ {self.criteria['e16_spearman']}, cận dưới CI > 0",
                    measured=f"rho {rho:.3f}, CI 95% [{low:.3f}; {high:.3f}]",
                    verdict=verdict(holds))

    def e17_reversal(self):
        """Inject ±32σ outliers at density f into each block: ACIQ vs MinMax, per-tensor INT4."""
        s, c = self.settings["e17"], self.criteria["e17"]
        fractions = self.config["a3"]["reversal_fractions"]
        seeds = range(s["first_seed"], s["first_seed"] + s["seeds"])
        minmax, aciq = self.strategies["minmax"], self.strategies["aciq_laplace"]
        runs, summary = [], []
        for meta, values in self.blocks:
            amplitude = s["amplitude_sigma"] * float(values.std())
            for seed in seeds:
                rng = np.random.default_rng(seed)
                order = rng.permutation(values.size)  # shared by every density and both methods
                signs = rng.choice((-1.0, 1.0), size=values.size)
                for fraction in fractions:
                    tensor = values.copy()
                    chosen = order[: round(fraction * values.size)]
                    tensor[chosen] = signs[chosen] * amplitude
                    request = ThresholdRequest(tensor, s["bits"])
                    runs.append(dict(tensor=meta["tensor"], seed=seed, outlier_fraction=fraction,
                                     mse_minmax=minmax.quantize(request).breakdown.mse_total,
                                     mse_aciq=aciq.quantize(request).breakdown.mse_total))
            for fraction in fractions:
                diff = np.array([r["mse_aciq"] - r["mse_minmax"] for r in runs
                                 if (r["tensor"], r["outlier_fraction"]) == (meta["tensor"], fraction)])
                point, low, high = interval(diff, np.ones_like(diff), self.analysis,
                                            np.random.default_rng(self.analysis["bootstrap_seed"]))
                summary.append(dict(tensor=meta["tensor"], outlier_fraction=fraction, seeds=diff.size,
                                    delta_aciq_minus_minmax=point, ci_low=low, ci_high=high,
                                    winner="aciq_laplace" if point < 0 else "minmax"))
        def count(fraction, name):
            return sum(r["winner"] == name for r in summary if r["outlier_fraction"] == fraction)
        aciq_low = count(c["aciq_fraction"], "aciq_laplace")
        minmax_high = count(c["minmax_fraction"], "minmax")
        first = {}
        for r in sorted(summary, key=lambda r: r["outlier_fraction"]):
            if r["winner"] == "minmax":
                first.setdefault(r["tensor"], r["outlier_fraction"])
        for r in summary:
            r["smallest_fraction_minmax_wins"] = first.get(r["tensor"], "")
        holds = aciq_low >= c["blocks"] and minmax_high >= c["blocks"]
        return runs, summary, dict(
            experiment="E17", owner="ThanhVien2, ThanhVien1",
            prediction=f"Ngoại lai {s['amplitude_sigma']}σ: f = 1/1024 ACIQ thắng ≥ {c['blocks']}/21 khối; f = 1/256 MinMax thắng ≥ {c['blocks']}/21",
            measured=f"f = 1/1024: ACIQ thắng {aciq_low}/21; f = 1/256: MinMax thắng {minmax_high}/21",
            verdict=verdict(holds))

    # ---- Part B: mechanisms, measuring tools ---------------------------------------------------------
    def e6_cross_term(self):
        """Expected cross term 2·e_cᵀΣe_r per row with Σ = (I + k·uuᵀ)/(1 + k/d), u = w/‖w‖."""
        s = self.settings["e6"]
        rows = []
        for meta, values in self.blocks:
            e_clip, e_round, _ = _sources_group(values, 4, self.group, s["percentile"])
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
        """Float32 restore (code − z)·fl32(scale) against its rounding bound; then inject an 8-ULP error."""
        s = self.settings["e7"]
        rng = np.random.default_rng(s["seed"])
        codes, zeros, scales, formats = [], [], [], []
        for bits in self.config["quantization"]["bits"]:
            top = (1 << bits) - 1
            code = rng.integers(0, top + 1, s["samples_per_format"])
            zero = rng.integers(0, top + 1, s["samples_per_format"])
            while np.any(same := code == zero):  # redraw the pair while code equals the zero-point
                code[same] = rng.integers(0, top + 1, int(same.sum()))
                zero[same] = rng.integers(0, top + 1, int(same.sum()))
            low, high = s["log2_scale"]
            codes.append(code), zeros.append(zero), scales.append(2.0 ** rng.uniform(low, high, code.size))
            formats += [f"INT{bits}"] * code.size
        q = np.concatenate(codes) - np.concatenate(zeros)  # exact integer difference
        s64 = np.concatenate(scales)
        s32 = s64.astype(np.float32)
        restored = q.astype(np.float32) * s32  # one float32 product
        exact_same_scale = q * s32.astype(np.float64)  # exact: <= 9 + 24 significant bits
        reference64 = q * s64  # float64 product, one rounding of the true value

        def check(values):
            same = np.abs(values.astype(np.float64) - exact_same_scale) > U32 * np.abs(exact_same_scale)
            bound64 = (2 * U32 + U32**2 + U64) * np.abs(reference64) / (1 - U64)
            original = np.abs(values.astype(np.float64) - reference64) > bound64
            return np.flatnonzero(same), np.flatnonzero(original)

        normal = bool(np.all(np.abs(restored) >= np.finfo(np.float32).tiny))
        before = check(restored)
        injected = restored.copy()
        target = 0
        for _ in range(s["ulps"]):  # move away from zero, i.e. increase |value|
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
        """Record vs cluster bootstrap coverage when 20 documents are each copied three times."""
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
        """E5 and E13 need the GPU run; mark them untested until its snapshot exists."""
        return [dict(experiment=e, owner=o, prediction=p, measured="chưa có lượt GPU trong data/saved_runs", verdict="untested")
                for e, o, p in (("E5", "ThanhVien4", "k(P99,9)/k(P99,75) trong [5; 40], cận dưới CI ≥ 2"),
                                ("E13", "ThanhVien1, ThanhVien3", "R_8/R_all ≥ 1,05 ở P99,9; R_all(P100) < R_all(P99,9)"))]


def posthoc_rule(config: Config) -> tuple[list[dict], list[dict]]:
    """POST-HOC off-centre rule: threshold fitted on the fit sets (after E4), accuracy on the unseen test set.

    INT4 weight MSE of the four methods at their own threshold rule, winners with the E4 tie rule.
    Returns per-block rows and one summary row per role (fit, test).
    """
    a3, settings = config["a3"], config["a3"]["posthoc_rule"]
    rule, bits, group = a3["decision_rule"], a3["decision_bits"], config["quantization"]["group_size"]
    tolerance = float(config["holdout"]["tie_tolerance"])
    strategies = build_all_strategies(config["quantization"])
    rows = []
    for role, name in [*(("fit", n) for n in settings["fit_sets"]), ("test", settings["test_set"])]:
        blocks = load_blocks(config, name)
        traits = {t["tensor"]: t for t in block_traits(config, blocks)}
        for meta, values in blocks:
            mse = {n: s.quantize(ThresholdRequest(values, bits)).breakdown.mse_total for n, s in strategies.items()}
            t = traits[meta["tensor"]]
            rows.append(dict(role=role, block_set=name, tensor=meta["tensor"], layer=meta["layer"],
                             projection=meta["projection"], bits=bits, n=values.size, max_abs_over_sigma=t["block_max_abs_over_sigma"],
                             pG_ge_4sigma=t["pG_ge_4sigma"],
                             off_centre=float(np.quantile(group_off_centre(values, group), settings["off_centre_quantile"])),
                             winners=winners(mse, tolerance), **{f"mse_{n}": v for n, v in mse.items()}))
    threshold = fit_off_centre_threshold([r for r in rows if r["role"] == "fit"], rule)
    for r in rows:
        r["threshold"] = threshold
        r["table_choice"] = table_choice(r["max_abs_over_sigma"], r["pG_ge_4sigma"], rule)
        r["posthoc_choice"] = posthoc_choice(r["off_centre"], r["max_abs_over_sigma"], r["pG_ge_4sigma"], threshold, rule)
        r["table_match"], r["posthoc_match"] = r["table_choice"] in r["winners"], r["posthoc_choice"] in r["winners"]
        r["winners"] = "+".join(sorted(r["winners"]))
    summary = [dict(role=role, layers="+".join(map(str, sorted({r["layer"] for r in subset}))), blocks=len(subset),
                    threshold=threshold, posthoc_correct=sum(r["posthoc_match"] for r in subset),
                    table_correct=sum(r["table_match"] for r in subset),
                    asym_best=sum("group128_asym" in r["winners"].split("+") for r in subset),
                    min_off_centre=min(r["off_centre"] for r in subset), max_off_centre=max(r["off_centre"] for r in subset))
               for role in ("fit", "test") for subset in [[r for r in rows if r["role"] == role]]]
    return rows, summary


def run_holdout(config: Config) -> dict[str, list[dict]]:
    """Deterministic CPU studies E4, E6-E10, E14-E17: detail tables plus ``holdout_verdicts``."""
    from src.gpu_holdout import gpu_tables

    study = Holdout(config)
    tables, verdicts = {}, []
    for name, method in (("e4_decision", study.e4_decision_table), ("e8_round_share", study.e8_round_share),
                         ("e9_skew", study.e9_skew), ("e14_extra_points", study.e14_extra_points),
                         ("e6_cross_term", study.e6_cross_term), ("e7_dequant_bound", study.e7_dequant_bound),
                         ("e10_cluster_coverage", study.e10_cluster_coverage)):
        tables[name], row = method()
        verdicts.append(row)
    pair = study.per_tensor_pair()
    tables["e15_e16_minmax_aciq"] = pair
    verdicts += [study.e15_bits(pair), study.e16_spearman(pair)]
    tables["e17_runs"], tables["e17_summary"], row = study.e17_reversal()
    verdicts.append(row)
    detail, gpu_verdicts = gpu_tables(config)
    tables.update(detail)
    verdicts += gpu_verdicts or study.e5_e13_pending()
    order = ["E4", "E8", "E9", "E14", "E15", "E16", "E17", "E5", "E6", "E7", "E10", "E13"]
    # Only E4 has a two-part verdict and a frozen table; the other rows leave those columns blank.
    tables["holdout_verdicts"] = aligned(sorted(verdicts, key=lambda r: order.index(r["experiment"])))
    tables["holdout_sweep"] = study.curves()
    return tables


def write_holdout(config: Config) -> dict[str, list[dict]]:
    """Run E4-E17 (CPU part plus GPU replay) into ``results/a3/holdout/`` with the E8 figure."""
    from src import block_studies as studies
    from src.io import save_table

    folder = config.path("results") / "a3" / "holdout"
    tables = run_holdout(config)
    study_blocks = load_blocks(config, config["holdout"]["blocks"])
    # du_doan_E4_E17.md normalises shapes by mean(w²); curve_bands divides by the square of the given scale
    scale = {meta["tensor"]: float(np.sqrt(np.mean(values**2))) for meta, values in study_blocks}
    tables["holdout_bands"] = list(studies.curve_bands(tables["holdout_sweep"], scale))
    tolerance = float(config["holdout"]["tie_tolerance"])
    minima = []
    for meta, _ in study_blocks:
        for bits in config["quantization"]["bits"]:
            for granularity in studies.GRANULARITY:
                rows = [r for r in tables["holdout_sweep"]
                        if (r["tensor"], r["bits"], r["granularity"]) == (meta["tensor"], bits, granularity)]
                minima.append(dict(tensor=meta["tensor"], bits=bits, granularity=granularity,
                                   percentile=best_percentile({r["percentile"]: r["mse_total"] for r in rows}, tolerance)))
    tables["holdout_minima"] = minima
    for name, rows in tables.items():
        save_table(folder / f"{name}.csv", rows)
    studies.plot_bands(folder / "e8_threshold_curves.png", tables["holdout_bands"], minima, scale="mean(w²)")
    return tables


# ---- Timing studies (non-deterministic, written next to the other benchmarks) ------------------------
def _cache_process(job):
    """One independent process of E11: warm/cold pairs of the Group128 INT4 quantize phase."""
    process, sizes, pairs, seed, flush_bytes, base_seed, bits, group = job
    flush = np.ones(flush_bytes // 8)
    order_rng = np.random.default_rng([seed, process])
    rows = []
    for size in sizes:
        values = np.random.default_rng(base_seed).normal(size=size)
        quantize_groupwise_numpy(values, bits, group)
        for pair in range(pairs):
            for kind in order_rng.permutation(["warm", "cold"]):
                if kind == "warm":
                    quantize_groupwise_numpy(values, bits, group)  # same computation, untimed
                else:
                    flush.sum()  # read 4 x L3, untimed
                start = perf_counter()
                quantize_groupwise_numpy(values, bits, group)
                rows.append(dict(process=process, size=size, pair=pair, kind=str(kind), seconds=perf_counter() - start))
    return rows


def _matmul_process(job):
    """E12 in a process whose BLAS thread count was fixed before NumPy loaded."""
    (out_features, in_features), token_counts, group, seed, base_seed, repeats, weight_std = job
    import numpy as np  # noqa: F811 - loaded after the thread variables were set
    from src.ops import NUMPY_OPS

    rng = np.random.default_rng(base_seed)
    weight = (rng.standard_normal(out_features * in_features) * weight_std).astype(np.float32).reshape(-1, group)
    scales = (np.abs(weight).max(axis=1) / 7).astype(np.float32)
    codes = np.clip(np.rint(weight / scales[:, None]), -7, 7).astype(np.int8)
    packed = NUMPY_OPS.pack_int4(codes)
    x_all = np.random.default_rng(seed).standard_normal((in_features, max(token_counts))).astype(np.float32)
    reference_w = (codes.astype(np.float64) * scales.astype(np.float64)[:, None]).reshape(out_features, in_features)
    rows = []
    for tokens in token_counts:
        x = x_all[:, :tokens]
        decode, multiply = [], []
        for _ in range(repeats + 1):  # first pass is the warm-up
            start = perf_counter()
            w = (NUMPY_OPS.unpack_int4(packed, (codes.size,)).reshape(-1, group).astype(np.float32)
                 * scales[:, None]).reshape(out_features, in_features)
            middle = perf_counter()
            y = w @ x
            end = perf_counter()
            decode.append(middle - start), multiply.append(end - middle)
        reference = reference_w @ x.astype(np.float64)
        d, m = float(np.median(decode[1:])), float(np.median(multiply[1:]))
        rows.append(dict(tokens=tokens, decode_seconds=d, matmul_seconds=m, decode_share=d / (d + m),
                         relative_error=float(np.linalg.norm(y - reference) / np.linalg.norm(reference))))
    return rows


def _timing_round(config: Config) -> dict:
    """One independent measurement of E11 (warm vs cold cache) and E12 (decode share of decode + matmul)."""
    from src.complexity import cache_sizes

    s, c = config["holdout"], config["holdout"]["criteria"]
    e11 = s["e11"]
    l3 = cache_sizes().get("L3", config["analysis"]["l3_fallback_bytes"])
    raw = []
    for process in range(e11["processes"]):
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            raw += pool.submit(_cache_process, (process, e11["sizes"], e11["pairs"], e11["seed"],
                                                e11["flush_multiple"] * l3, config["seed"], e11["bits"],
                                                config["quantization"]["group_size"])).result()
    cache = []
    for process in range(e11["processes"]):
        for size in e11["sizes"]:
            med = {k: float(np.median([r["seconds"] for r in raw if (r["process"], r["size"], r["kind"]) == (process, size, k)]))
                   for k in ("warm", "cold")}
            cache.append(dict(process=process, size=size, l3_bytes=l3, median_warm=med["warm"], median_cold=med["cold"],
                              cold_over_warm=med["cold"] / med["warm"]))
    ratio = {size: float(np.median([r["cold_over_warm"] for r in cache if r["size"] == size])) for size in e11["sizes"]}
    small, large = e11["sizes"]
    gap = ratio[small] - ratio[large]

    e12 = s["e12"]
    threads = str(e12["blas_threads"])
    saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({k: threads for k in saved})
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            matmul = pool.submit(_matmul_process, (tuple(e12["shape"]), e12["tokens"], config["quantization"]["group_size"],
                                                   e12["seed"], config["seed"], e12["repeats"], e12["weight_std"])).result()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    share = {r["tokens"]: r["decode_share"] for r in matmul}
    t1, t128 = e12["tokens"]
    return dict(raw=raw, cache=cache, matmul=matmul, gap=gap, share=share,
                e11=verdict(gap >= c["e11_gap"]),
                e12=verdict(share[t1] >= c["e12"]["t1_share"] and share[t1] - share[t128] >= c["e12"]["drop"]))


def run_timing(config: Config) -> dict[str, list[dict]]:
    """E11 and E12 repeated in independent rounds; a verdict stands only if every round gives it, else 'unstable'."""
    s, c = config["holdout"], config["holdout"]["criteria"]
    rounds = [_timing_round(config) for _ in range(s["timing_rounds"])]
    tagged = lambda key: [dict(round=k, **r) for k, part in enumerate(rounds) for r in part[key]]
    agreed = lambda key: rounds[0][key] if len({part[key] for part in rounds}) == 1 else "unstable"
    small, large = s["e11"]["sizes"]
    t1, t128 = s["e12"]["tokens"]
    listed = lambda values: ", ".join(f"{v:.3f}" for v in values)
    verdicts = [
        dict(experiment="E11", owner="ThanhVien3, ThanhVien1",
             prediction=f"Tỉ số lạnh/ấm ở N = {small} lớn hơn ở N = {large} ít nhất {c['e11_gap']}",
             measured=f"hiệu lạnh/ấm theo vòng: {listed(p['gap'] for p in rounds)} ({len(rounds)} vòng, "
                      f"mỗi vòng trung vị {s['e11']['processes']} tiến trình)",
             verdict=agreed("e11")),
        dict(experiment="E12", owner="ThanhVien4, ThanhVien3",
             prediction=f"Phần giải lượng tử ≥ {c['e12']['t1_share']} ở T = {t1}, giảm ≥ {c['e12']['drop']} ở T = {t128}",
             measured=f"phần giải lượng tử theo vòng: T = {t1}: {listed(p['share'][t1] for p in rounds)}; "
                      f"T = {t128}: {listed(p['share'][t128] for p in rounds)}; {s['e12']['blas_threads']} luồng BLAS",
             verdict=agreed("e12")),
    ]
    return {"e11_cache_raw": tagged("raw"), "e11_cache": tagged("cache"), "e12_decode_share": tagged("matmul"),
            "timing_verdicts": verdicts}
