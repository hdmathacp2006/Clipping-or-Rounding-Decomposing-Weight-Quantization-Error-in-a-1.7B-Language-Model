"""The checksum list of the files that are not submitted: complete, consistent with the runs, and able to catch damage."""
import hashlib
from pathlib import Path

import pytest
import yaml

from scripts.download_assets import CHECKSUMS, verify
from src.core.io import read_json

ROOT = Path(__file__).resolve().parents[1]
FILES = {f["path"]: f for f in read_json(CHECKSUMS)["files"]}


def test_every_model_and_text_of_the_config_has_a_checksum_at_the_same_revision():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    extra = config["extra_assets"]
    wanted = {"model/model.safetensors": config["model"], f"dataset/{config['dataset']['file']}": config["dataset"]}
    wanted |= {f"extra/models/{name}/model.safetensors": spec for name, spec in extra["models"].items()}
    wanted |= {f"extra/texts/{name}/{spec['file']}": spec for name, spec in extra["texts"].items()}
    assert {p: (f["repo"], f["revision"]) for p, f in FILES.items()} == {p: (s["repo"], s["revision"]) for p, s in wanted.items()}


def test_checksums_are_those_recorded_by_the_gpu_runs():
    used = read_json(ROOT / "data/saved_runs/generalize/han-che-20261225/full/model.json")["assets"]
    parent = read_json(ROOT / "data/blocks/parent.json")
    recorded = {"model/model.safetensors": parent["checkpoint_sha256"], used["dataset_parquet"]: used["dataset_sha256"]}
    recorded |= {f"extra/models/{name}/model.safetensors": spec["sha256"] for name, spec in used["extra"]["models"].items()}
    recorded |= {f"extra/texts/{name}/{spec['file']}": spec["sha256"] for name, spec in used["extra"]["texts"].items()}
    assert {path: f["sha256"] for path, f in FILES.items()} == recorded


@pytest.mark.parametrize("damage, message", [(None, None), ("flip", "SHA-256 mismatch"), ("cut", "bytes, expected"), ("delete", "missing")])
def test_a_damaged_download_is_caught(tmp_path, damage, message):
    content = bytes(range(256)) * 8
    item = dict(path="model/small.bin", bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
    target = tmp_path / item["path"]
    target.parent.mkdir()
    target.write_bytes({None: content, "flip": content[:-1] + b"\x00", "cut": content[:-1], "delete": content}[damage])
    if damage == "delete":
        target.unlink()
    errors = verify([item], tmp_path)
    assert errors == [] if message is None else message in errors[0]
