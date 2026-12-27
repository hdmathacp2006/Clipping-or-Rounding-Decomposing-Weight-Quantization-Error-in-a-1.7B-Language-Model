"""Injected-error tests: corrupt one measurement on purpose and prove the project's own check flags it.

Each test first shows the clean measurement passes the check, then injects a single, small error
(a rounding sum off by 1e-9, one dequantized weight off by a few float32 ULP, two documents swapped
between FP32 and the quantized run, one flipped byte in a snapshot) and asserts the check now fails.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.experiments.rounding_bounds import U32, fp32_dequant_bounds, identity_bound, rescaling_term, sinq_dequant_bounds
from src.core.config import Config
from src.gpu.decompose import analyze_sources
from src.core.io import read_json, sha256_file, verify_inventory, write_json
from src.quant.quantize import ErrorBreakdown, quantize_groupwise_numpy, quantize_tensor
from src.quant.tv3_sinq import quantize_sinq

GROUP = 128


def laplace(n: int = 64 * GROUP, seed: int = 7) -> np.ndarray:
    """Seeded Laplace weights, the distribution the A3 thresholds are built for."""
    return np.random.default_rng(seed).laplace(0.0, 0.05, size=n)


def breakdown_and_round_errors(granularity: str) -> tuple[ErrorBreakdown, np.ndarray]:
    """Return the measured breakdown and the per-element rounding errors behind ``sum_round``."""
    values = laplace()
    if granularity == "tensor":
        threshold = float(np.quantile(np.abs(values), 0.99))  # 1% clipped, so every SSE term is non-zero
        result = quantize_tensor(values, bits=4, threshold=threshold)
        clipped = np.clip(values, -threshold, threshold)
    elif granularity == "sinq":
        result = quantize_sinq(values, 4, GROUP).result
        clipped = values  # P100: only the range ends can move, by rounding the zero-point
    else:
        result, _ = quantize_groupwise_numpy(values, 4, GROUP)  # P100 per group: nothing clipped
        clipped = values
    return result.breakdown, clipped - np.asarray(result.restored, dtype=np.float64)


def identity_holds(breakdown: ErrorBreakdown) -> bool:
    """The check used for the report: SSE identity residual within its float64 bound."""
    row = breakdown.to_row()
    return row["identity_residual"] <= identity_bound(row) + rescaling_term(row, float(np.sqrt(np.mean(laplace() ** 2))))


@pytest.mark.parametrize("granularity", ("tensor", "group", "sinq"))
@pytest.mark.parametrize("corruption", ("round_sum_times_1_plus_1e-9", "drop_one_round_term"))
def test_identity_bound_flags_corrupted_round_sum(granularity: str, corruption: str) -> None:
    """mse_total = mse_clip + mse_round + mse_cross must break when sum_round is wrong."""
    clean, e_round = breakdown_and_round_errors(granularity)
    assert clean.mse_round > 0
    assert identity_holds(clean)

    if corruption == "drop_one_round_term":
        bad_sum = clean.sum_round - float(np.max(e_round**2))
    else:
        bad_sum = clean.sum_round * (1 + 1e-9)
    corrupted = dataclasses.replace(clean, sum_round=bad_sum)
    assert not identity_holds(corrupted)


def test_fp32_dequant_bound_flags_one_perturbed_weight(tmp_path) -> None:
    """|ŵ32 − ŵ64| <= (2u32 + u32²)|ŵ64| holds on clean data and flags exactly one shifted weight."""
    values = laplace()
    config = Config(tmp_path, {"quantization": {"group_size": GROUP, "bits": [4, 8]}}, "test")
    rows = list(fp32_dequant_bounds(config, [({"tensor": "laplace"}, values)]))
    assert len(rows) == 6 and all(row["violations"] == 0 for row in rows)

    # Same float32 restore as fp32_dequant_bounds, then move one weight 8 float32 ULP.
    # A float32 ULP is more than u32·|x|, so 8 ULP clears the honest rounding error plus the bound.
    result, scales = quantize_groupwise_numpy(values, 4, GROUP)
    r64 = np.asarray(result.restored, dtype=np.float64)
    r32 = (result.codes.astype(np.float32).reshape(-1, GROUP) * scales.astype(np.float32)[:, None]).ravel()
    bound = (2 * U32 + U32**2) * np.abs(r64)
    assert not np.any(np.abs(r32.astype(np.float64) - r64) > bound)

    target = int(np.argmax(np.abs(r64)))
    for _ in range(8):
        r32[target] = np.nextafter(r32[target], np.float32(np.inf))
    flagged = np.flatnonzero(np.abs(r32.astype(np.float64) - r64) > bound)
    assert flagged.tolist() == [target]


def test_sinq_dequant_bound_flags_one_perturbed_column_scale(monkeypatch, tmp_path) -> None:
    """SINQ128 stores one more scale per column: clean data stay within (1 + u32)^4 - 1, one column scale off by 8 ULP does not."""
    import src.experiments.rounding_bounds as module

    settings = {"rounds": 16}
    config = Config(tmp_path, {"quantization": {"group_size": GROUP, "bits": [4, 8], "sinq": settings}}, "test")
    tiles = [({"tensor": "laplace", "rows": 64}, laplace())]
    clean = list(sinq_dequant_bounds(config, tiles))
    assert [r["granularity"] for r in clean] == ["sinq", "sinq"] and all(r["violations"] == 0 for r in clean)
    assert all(0.5 < r["max_diff_over_bound"] <= 1 for r in clean)  # the bound is tight, not a formality

    def shifted(*args, **kwargs):
        """The stored scale of column 3 no longer matches the one used for the MSE."""
        out = quantize_sinq(*args, **kwargs)
        columns = out.col_scales.copy()
        columns[3] *= 1 + 16 * U32
        return dataclasses.replace(out, col_scales=columns)

    monkeypatch.setattr(module, "quantize_sinq", shifted)
    assert all(0 < r["violations"] <= 64 for r in sinq_dequant_bounds(config, tiles))


def write_decompose_snapshot(root, ref_docs: list[dict], q_docs: list[dict]):
    """Fake ``snapshots/decompose/<run>/full`` folder with decompose.json and its SHA-256 manifest."""
    folder = root / "snapshots" / "decompose" / "run-test" / "full"
    score = dict(method="minmax", bits=4, kind="full", ppl=1.0, delta_ppl=0.0, mse=1e-4,
                 breakdown=dict(n=1, mse_clip=5e-5, mse_round=5e-5), doc_stats=q_docs)
    payload = dict(run_id="run-test", evaluation=dict(fp32_reference=dict(doc_stats=ref_docs),
                                                      minmax_int4_full=score))
    write_json(folder / "decompose.json", payload)
    write_json(folder / "manifest.json", {"files": {"decompose.json": sha256_file(folder / "decompose.json")}})
    return folder


def test_paired_bootstrap_flags_mispaired_documents(tmp_path) -> None:
    """Clean pairs give the hand-computed dnll inside its CI; swapping two documents raises."""
    config = Config(tmp_path, {"paths": {"snapshots": "snapshots"},
                               "analysis": {"confidence": 0.95, "bootstrap_seed": 0, "bootstrap_samples": 2000}}, "test")
    tokens = [100, 250, 80, 400, 170, 60]
    ref_nll = [230.0, 610.0, 190.0, 905.0, 400.0, 150.0]
    shift = [2.0, 6.0, 1.0, 9.0, 3.0, 2.0]
    ref_docs = [dict(nll=n, tokens=t) for n, t in zip(ref_nll, tokens)]
    q_docs = [dict(nll=n + s, tokens=t) for n, s, t in zip(ref_nll, shift, tokens)]

    write_decompose_snapshot(tmp_path, ref_docs, q_docs)
    (row,), _ = analyze_sources(config)
    assert row["dnll"] == pytest.approx(sum(shift) / sum(tokens), rel=1e-12)
    assert row["dnll_low"] <= row["dnll"] <= row["dnll_high"]

    # Mispair: documents 0 and 1 of the quantized run swapped. The manifest is rewritten so the
    # integrity check passes and only the pairing check stands between this input and the CI.
    q_docs[0], q_docs[1] = q_docs[1], q_docs[0]
    write_decompose_snapshot(tmp_path, ref_docs, q_docs)
    with pytest.raises(ValueError, match="per-document token counts differ from FP32"):
        analyze_sources(config)


def test_snapshot_manifest_flags_one_flipped_byte(tmp_path) -> None:
    """verify_inventory accepts an intact snapshot and rejects it after one byte changes."""
    write_json(tmp_path / "snapshot.json", {"run_id": "run-test", "delta_ppl": 0.125, "doc_nll": [1.5, 2.25]})
    manifest = {"files": {"snapshot.json": sha256_file(tmp_path / "snapshot.json")}}
    write_json(tmp_path / "manifest.json", manifest)
    verify_inventory(tmp_path, read_json(tmp_path / "manifest.json")["files"])

    data = bytearray((tmp_path / "snapshot.json").read_bytes())
    position = data.index(b"0.125") + 4
    data[position] ^= 0x01  # "0.125" -> "0.124": still valid JSON, a silently wrong number
    (tmp_path / "snapshot.json").write_bytes(bytes(data))
    assert read_json(tmp_path / "snapshot.json")["delta_ppl"] == 0.124
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_inventory(tmp_path, read_json(tmp_path / "manifest.json")["files"])
