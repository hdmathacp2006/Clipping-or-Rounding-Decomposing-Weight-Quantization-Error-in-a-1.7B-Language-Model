"""Đọc các bộ trọng số thật cắt từ Qwen, và hàm đã dùng để cắt chúng.

``data/blocks`` (32 hàng quanh hàng chứa max|w|, 21 ma trận: 3 tầng x 7 phép chiếu), ``data/tiles`` (mọi hàng, 128 cột) và hai bộ giữ
lại. Mỗi nhóm 128 trong đó là 128 trọng số thật đứng cạnh nhau.
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from src.core.config import Config
from src.core.io import read_json, sha256_file, write_json


def load_blocks(config: Config, name: str = "blocks") -> list[tuple[dict, np.ndarray]]:
    """Danh sách ``(thông tin, trọng số FP64)`` của bộ ``name``, sau khi kiểm SHA-256."""
    folder = config.path(name)
    parent = read_json(folder / "parent.json")
    path = folder / "blocks_bf16.npy"
    if parent["revision"] != config["model"]["revision"] or parent["blocks_npy_sha256"] != sha256_file(path):
        raise ValueError("Block fixture provenance mismatch")
    bits = np.load(path, allow_pickle=False)
    values = (bits.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return [(meta, values[meta["offset"]: meta["offset"] + meta["size"]]) for meta in parent["tensors"]]


def extract_set(config: Config, name: str, checkpoint: Path, folder: Path) -> list[dict]:
    """Cắt bộ ``name`` ra khỏi checkpoint và ghi kèm nguồn gốc vào ``folder``.

    Bộ có ``rows`` giữ nguyên các hàng liền nhau; bộ có ``columns`` giữ mọi hàng của bấy nhiêu cột kề nhau, bắt đầu ở bội số của số cột.
    ``anchor: middle`` lấy phần giữa, còn lại lấy phần chứa |w| lớn nhất. Lưu nguyên bit BF16 nên không mất gì.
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
