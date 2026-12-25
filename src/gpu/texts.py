"""Các tập văn bản dùng để chấm mô hình, và nơi đặt mô hình trên ổ dữ liệu của Modal.

    /assets/model, /assets/dataset          Qwen3-1.7B-Base và WikiText-2 test (tải từ đầu đồ án)
    /assets/extra/models/<tên>              mô hình thêm, ví dụ SmolLM2-1.7B
    /assets/extra/texts/<tên>/<tệp>         văn bản thêm: WikiText-2 validation, C4 tiếng Anh
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterable

from src.core.config import Config
from src.core.io import read_json, sha256_file, write_json
from src.gpu.checkpoint import load_wikitext_articles


def model_folder(assets_root: Path, model: str) -> Path:
    """Thư mục checkpoint của ``model``; ``qwen`` là mô hình chính."""
    return assets_root / "model" if model == "qwen" else assets_root / "extra" / "models" / model


def prepare_extra(config: Config, assets_root: Path) -> dict[str, Any]:
    """Tải mọi mô hình và văn bản trong ``extra_assets`` đúng phiên bản đã ghi; trả bản kê có SHA-256."""
    from huggingface_hub import hf_hub_download, snapshot_download

    extra, manifest = config["extra_assets"], {"models": {}, "texts": {}}
    for name, spec in extra["models"].items():
        folder = model_folder(assets_root, name)
        snapshot_download(repo_id=spec["repo"], revision=spec["revision"], local_dir=str(folder),
                          allow_patterns=["*.json", "*.safetensors", "*.txt"], ignore_patterns=["onnx/*", "runs/*"])
        manifest["models"][name] = dict(repo=spec["repo"], revision=spec["revision"],
                                        sha256=sha256_file(folder / "model.safetensors"))
    for name, spec in extra["texts"].items():
        path = hf_hub_download(repo_id=spec["repo"], repo_type="dataset", revision=spec["revision"], filename=spec["file"],
                               local_dir=str(assets_root / "extra" / "texts" / name))
        manifest["texts"][name] = dict(repo=spec["repo"], revision=spec["revision"], file=spec["file"], sha256=sha256_file(path))
    write_json(assets_root / "extra" / "manifest.json", manifest)
    return manifest


def check_assets(config: Config, assets_root: Path, extra: bool) -> dict[str, Any]:
    """Báo lỗi nếu mô hình hay văn bản đã tải khác với ``config.yaml``; trả bản kê để ghi vào bản lưu."""
    manifest = read_json(assets_root / "manifest.json")
    for part in ("model", "dataset"):
        if (manifest[f"{part}_repo"], manifest[f"{part}_revision"]) != (config[part]["repo"], config[part]["revision"]):
            raise ValueError(f"Prepared {part} differs from config.yaml")
    if sha256_file(assets_root / manifest["dataset_parquet"]) != manifest["dataset_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    if extra:
        found = read_json(assets_root / "extra" / "manifest.json")
        for part in ("models", "texts"):
            for name, spec in config["extra_assets"][part].items():
                if found[part][name]["revision"] != spec["revision"]:
                    raise ValueError(f"Prepared {name} differs from config.yaml")
        for name, spec in found["texts"].items():
            if sha256_file(assets_root / "extra" / "texts" / name / spec["file"]) != spec["sha256"]:
                raise ValueError(f"{name}: checksum mismatch")
        manifest["extra"] = found
    return manifest


def read_documents(config: Config, assets_root: Path, text: str) -> list[str]:
    """Các tài liệu của một tập, theo thứ tự trong tệp gốc."""
    heading = config["dataset"]["article_heading"]
    if text == "wikitext_test":
        return load_wikitext_articles(assets_root / read_json(assets_root / "manifest.json")["dataset_parquet"], heading)
    path = assets_root / "extra" / "texts" / text / config["extra_assets"]["texts"][text]["file"]
    if path.suffix == ".parquet":
        return load_wikitext_articles(path, heading)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line)["text"] for line in stream]


def take_tokens(documents: Iterable[list[int]], limit: int | None) -> list[list[int]]:
    """Những tài liệu đầu tiên cho tới khi đủ ``limit`` token (giữ trọn tài liệu cuối); ``None`` là lấy hết."""
    if limit is None:
        return list(documents)
    chosen, total = [], 0
    for tokens in documents:
        if total >= limit:
            break
        chosen.append(tokens)
        total += len(tokens)
    return chosen


def load_windows(config: Config, assets_root: Path, tokenizer_folder: Path, text: str, documents: int | None, pilot: bool) -> tuple:
    """Tách token và cắt cửa sổ, cùng ``context`` và ``stride`` với lượt chính; ``pilot`` chỉ lấy vài cửa sổ của hai bài đầu."""
    from transformers import AutoTokenizer

    from src.gpu.evaluator import WindowBuilder

    settings = config["evaluation"]
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_folder), local_files_only=True)
    limit = None if text == "wikitext_test" else config["extra_assets"]["texts"][text].get("tokens")
    raw = read_documents(config, assets_root, text)[: int(settings["pilot_articles"]) if pilot else documents]
    tokens = take_tokens((tokenizer.encode(t, add_special_tokens=False) for t in raw), limit)
    builder = WindowBuilder(context=int(settings["context"]), stride=int(settings["stride"]))
    windows = builder.build(tokens)
    builder.verify_no_duplicates(windows, [len(t) for t in tokens])
    if not pilot:
        return windows
    ordered = sorted(windows, key=lambda w: (w.doc_start, w.doc_index))
    return tuple(ordered[: int(settings["pilot_windows"])])
