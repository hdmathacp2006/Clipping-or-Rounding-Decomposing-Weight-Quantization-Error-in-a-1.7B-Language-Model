"""Fixtures shared by the tests that read ``results/``."""
from pathlib import Path

import pytest
import yaml

from src.core.io import read_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def submitted_run() -> None:
    """Skip a test whose expected values belong to the submitted seed and weights.

    Such a test checks sentences of the report. After a change of ``seed`` or of the weight files in config.yaml, ``run_all.py``
    measures other numbers, so only the tests of the code itself remain meaningful.
    """
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    if config["seed"] != config["report_seed"]:
        pytest.skip("the expected values belong to the submitted seed")
    if any(read_json(ROOT / config["paths"][name] / "parent.json")["blocks_npy_sha256"] != sha for name, sha in config["report_data"].items()):
        pytest.skip("the expected values belong to the submitted weight sets")
