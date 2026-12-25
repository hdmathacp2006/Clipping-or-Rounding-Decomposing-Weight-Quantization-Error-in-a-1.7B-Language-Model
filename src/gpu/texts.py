"""Các tập văn bản dùng để chấm mô hình, và nơi đặt chúng trên ổ dữ liệu của Modal.

    /assets/model, /assets/dataset          Qwen3-1.7B-Base và WikiText-2 test (tải từ đầu đồ án)
    /assets/extra/texts/<tên>/<tệp>         WikiText-2 validation, chỉ dùng để chọn ngưỡng cắt
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import Config
from src.core.io import read_json, sha256_file, write_json
from src.gpu.checkpoint import load_wikitext_articles


def prepare_extra(config: Config, assets_root: Path) -> dict[str, Any]:
    """Tải mọi văn bản trong ``extra_assets`` đúng phiên bản đã ghi; trả bản kê có SHA-256."""
    from huggingface_hub import hf_hub_download

    manifest: dict[str, Any] = {"texts": {}}
    for name, spec in config["extra_assets"].items():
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
        for name, spec in config["extra_assets"].items():
            if found["texts"][name]["revision"] != spec["revision"]:
                raise ValueError(f"Prepared {name} differs from config.yaml")
            if sha256_file(assets_root / "extra" / "texts" / name / spec["file"]) != found["texts"][name]["sha256"]:
                raise ValueError(f"{name}: checksum mismatch")
        manifest["extra"] = {"texts": {name: found["texts"][name] for name in config["extra_assets"]}}
    return manifest


def read_documents(config: Config, assets_root: Path, text: str) -> list[str]:
    """Các tài liệu của một tập, theo thứ tự trong tệp gốc."""
    heading = config["dataset"]["article_heading"]
    if text == "wikitext_test":
        return load_wikitext_articles(assets_root / read_json(assets_root / "manifest.json")["dataset_parquet"], heading)
    return load_wikitext_articles(assets_root / "extra" / "texts" / text / config["extra_assets"][text]["file"], heading)


def load_windows(config: Config, assets_root: Path, tokenizer_folder: Path, text: str, documents: int | None, pilot: bool) -> tuple:
    """Tách token và cắt cửa sổ, cùng ``context`` và ``stride`` với lượt chính; ``pilot`` chỉ lấy vài cửa sổ của hai bài đầu."""
    from transformers import AutoTokenizer

    from src.gpu.evaluator import WindowBuilder

    settings = config["evaluation"]
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_folder), local_files_only=True)
    raw = read_documents(config, assets_root, text)[: int(settings["pilot_articles"]) if pilot else documents]
    tokens = [tokenizer.encode(t, add_special_tokens=False) for t in raw]
    builder = WindowBuilder(context=int(settings["context"]), stride=int(settings["stride"]))
    windows = builder.build(tokens)
    builder.verify_no_duplicates(windows, [len(t) for t in tokens])
    if not pilot:
        return windows
    ordered = sorted(windows, key=lambda w: (w.doc_start, w.doc_index))
    return tuple(ordered[: int(settings["pilot_windows"])])
