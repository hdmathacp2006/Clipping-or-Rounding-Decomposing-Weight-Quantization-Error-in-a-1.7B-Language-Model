"""Threshold sweep on tail-preserving contiguous row blocks of 21 Qwen projections (3 layers x 7).

Blocks come from ``scripts/extract_blocks.py``: whole consecutive rows around the row holding
max|w|, so each block keeps its tensor's largest weight and every group of 128 is 128 real
neighbouring weights. Group results are exact for these groups; per-tensor thresholds come
from the block's own percentiles (the block over-represents the tail slightly). SINQ128 is not measured here: it
needs whole columns, see ``src/sinq_studies.py``.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from src.config import Config
from src.io import read_json, sha256_file, write_json
from src.quantize import quantize_groupwise_asym, quantize_groupwise_numpy, quantize_tensor


def load_blocks(config: Config, name: str = "blocks") -> list[tuple[dict, np.ndarray]]:
    """Return ``(metadata, float64 block)`` pairs of block set ``name`` after SHA-256 verification."""
    folder = config.path(name)
    parent = read_json(folder / "parent.json")
    path = folder / "blocks_bf16.npy"
    if parent["revision"] != config["model"]["revision"] or parent["blocks_npy_sha256"] != sha256_file(path):
        raise ValueError("Block fixture provenance mismatch")
    bits = np.load(path, allow_pickle=False)
    values = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return [(meta, values[meta["offset"]: meta["offset"] + meta["size"]]) for meta in parent["tensors"]]


def extract_set(config: Config, name: str, checkpoint: Path, folder: Path) -> list[dict]:
    """Cut block set ``name`` out of a safetensors checkpoint and write it with its provenance to ``folder``.

    A set with ``rows`` keeps whole consecutive rows; a set with ``columns`` keeps all rows of that many neighbouring
    columns, starting at a multiple of the count. ``anchor: middle`` takes the middle, otherwise the part holding the
    tensor's largest |w|. Raw BF16 bits (uint16) are stored, so nothing is lost.
    """
    settings = config[name]
    middle = settings.get("anchor", "max") == "middle"
    with checkpoint.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
    data = np.memmap(checkpoint, dtype=np.uint8, mode="r")
    parts, tensors = [], []
    names = [f"model.layers.{layer}.{group}.{projection}.weight" for layer in settings["layers"]
             for group, projections in config["model"]["projections"].items() for projection in projections]
    for tensor in names:
        entry = header[tensor]
        if entry["dtype"] != "BF16":
            raise ValueError(f"{tensor}: expected BF16, got {entry['dtype']}")
        start, end = (8 + header_size + offset for offset in entry["data_offsets"])
        raw = np.frombuffer(data[start:end], dtype="<u2").reshape(entry["shape"])
        values = (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
        magnitude = np.abs(values)
        if "columns" in settings:
            width = settings["columns"]
            count = raw.shape[1] // width
            first = width * (count // 2 if middle else int(magnitude.max(axis=0).argmax()) // width)
            part, position = raw[:, first: first + width], dict(first_column=first, columns=width, rows=raw.shape[0])
        else:
            rows = settings["rows"]
            peak = int(magnitude.max(axis=1).argmax())
            first = (raw.shape[0] - rows) // 2 if middle else min(max(peak - rows // 2, 0), raw.shape[0] - rows)
            part, position = raw[first: first + rows], dict(first_row=first, rows=rows)
        sigma = float(values.std())
        tensors.append(dict(tensor=tensor, layer=int(tensor.split(".")[2]), projection=tensor.split(".")[-2],
                            shape=entry["shape"], **position, offset=sum(p.size for p in parts), size=int(part.size),
                            tensor_sigma=sigma, tensor_mean_abs=float(magnitude.mean()),
                            tensor_max_abs=float(magnitude.max()),
                            tensor_max_abs_over_sigma=float(magnitude.max()) / sigma,
                            tensor_bytes_sha256=hashlib.sha256(raw.tobytes()).hexdigest()))
        parts.append(part.ravel())
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "blocks_bf16.npy", np.concatenate(parts))
    write_json(folder / "parent.json", dict(
        model=config["model"]["repo"], revision=config["model"]["revision"], file=checkpoint.name,
        checkpoint_sha256=sha256_file(checkpoint), anchor=settings.get("anchor", "max"),
        encoding="uint16 BF16 bits, row-major, blocks concatenated",
        blocks_npy_sha256=sha256_file(folder / "blocks_bf16.npy"), tensors=tensors))
    return tensors


def block_curves(config: Config, blocks):
    q = config["quantization"]
    grid = sorted(set(q["percentiles"] + config["a3"]["refinement_percentiles"]))
    for meta, values in blocks:
        for bits in q["bits"]:
            for percentile in grid:
                threshold = float(np.quantile(np.abs(values), percentile))
                measured = {
                    "tensor": quantize_tensor(values, bits, threshold),
                    "group": quantize_groupwise_numpy(values, bits, q["group_size"], percentile=percentile)[0],
                    "group_asym": quantize_groupwise_asym(values, bits, q["group_size"], percentile=percentile)[0],
                }
                for granularity, result in measured.items():
                    yield dict(tensor=meta["tensor"], layer=meta["layer"], projection=meta["projection"],
                               bits=bits, granularity=granularity, percentile=percentile,
                               **result.breakdown.to_row())


def block_minima(curves):
    best = {}
    for row in curves:
        key = (row["tensor"], row["bits"], row["granularity"])
        if key not in best or row["mse_total"] < best[key]["mse_total"]:
            best[key] = row
    for row in best.values():
        yield dict(row, round_share=row["mse_round"] / row["mse_total"])


def minima_summary(config: Config, minima):
    """Spread of the per-tensor optimum p* and a tensor-bootstrap CI of its median."""
    analysis = config["analysis"]
    rng = np.random.default_rng(analysis["bootstrap_seed"])
    alpha = (1 - analysis["confidence"]) / 2
    keys = sorted({(r["bits"], r["granularity"]) for r in minima})
    for bits, granularity in keys:
        rows = [r for r in minima if (r["bits"], r["granularity"]) == (bits, granularity)]
        p = np.array([r["percentile"] for r in rows])
        draws = np.median(rng.choice(p, size=(analysis["bootstrap_samples"], p.size)), axis=1)
        low, high = np.quantile(draws, [alpha, 1 - alpha])
        lowest, highest = rows[int(p.argmin())], rows[int(p.argmax())]
        yield dict(bits=bits, granularity=granularity, tensors=p.size, median_p=float(np.median(p)),
                   ci_low=float(low), ci_high=float(high), min_p=float(p.min()), max_p=float(p.max()),
                   lowest_tensor=lowest["tensor"], highest_tensor=highest["tensor"],
                   median_round_share=float(np.median([r["round_share"] for r in rows])),
                   share_p100=float(np.mean(p == 1.0)))


def block_traits(config: Config, blocks):
    """Amplitude, kurtosis and outlier density pG of each real block: the decision-table axes."""
    from src.sweep import tensor_traits

    for meta, values in blocks:
        sigma = float(values.std())
        traits = tensor_traits(meta["tensor"], values, config["quantization"]["group_size"],
                               config["a3"]["reversal_severities"])
        yield dict(tensor=meta["tensor"], block_size=values.size, first_row=meta["first_row"],
                   block_max_abs_over_sigma=float(np.abs(values).max()) / sigma,
                   tensor_max_abs_over_sigma=meta["tensor_max_abs_over_sigma"],
                   block_keeps_tensor_max=bool(np.isclose(np.abs(values).max(), meta["tensor_max_abs"])),
                   kurtosis=traits["kurtosis"],
                   **{k: v for k, v in traits.items() if k.startswith(("fraction_ge", "pG_ge"))})


def run_blocks(config: Config) -> dict[str, list[dict]]:
    """Write ``results/a3/blocks_*.csv``, the identity and FP32 bounds and the group-size figure."""
    from src import block_studies as studies
    from src.io import read_csv_rows, save_table

    folder = config.path("results") / "a3"
    blocks = load_blocks(config)
    sigma = studies.sigmas(blocks)
    curves = list(block_curves(config, blocks))
    minima = list(block_minima(curves))
    traits = list(block_traits(config, blocks))
    bands = list(studies.curve_bands(curves, sigma))
    grids = list(studies.group_size_grids(config, blocks, sigma))
    grid_summary = list(studies.group_grid_summary(grids))
    signal = list(studies.signal_correlation(config, blocks))
    fixture_curves = read_csv_rows(folder / "percentile_sweep.csv")
    tables = {"blocks_sweep": curves, "blocks_minima": minima,
              "blocks_summary": list(minima_summary(config, minima)),
              "blocks_traits": traits,
              "blocks_curve_bands": bands,
              "blocks_group_grids": grids, "blocks_group_grid_summary": grid_summary,
              "signal_correlation": signal, "signal_correlation_summary": list(studies.signal_summary(signal)),
              "identity_bound": list(studies.identity_bounds({"fixture": fixture_curves, "blocks": curves})),
              "fp32_dequant_bound": list(studies.fp32_dequant_bounds(config, blocks))}
    tables["switch_sweep"] = studies.switch_sweep(config, blocks)
    tables["switch_summary"] = studies.switch_summary(config, tables["switch_sweep"])
    for name, rows in tables.items():
        save_table(folder / f"{name}.csv", rows)
    studies.plot_group_grids(folder / "blocks_group_size_tradeoff.png", grid_summary)
    tables["blocks_curves"] = curves
    return tables
