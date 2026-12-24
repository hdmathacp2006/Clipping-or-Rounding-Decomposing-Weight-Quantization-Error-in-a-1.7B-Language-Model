from pathlib import Path

import numpy as np
import pytest
import yaml

from src.quantize import quantize_groupwise_numpy
from src.strategies import AciqLaplace, ThresholdRequest, build_all_strategies


@pytest.mark.parametrize("name", ("minmax", "aciq_laplace", "group128_asym", "group128_quant"))
def test_four_strategies_round_trip(name):
    values = np.array([-2, -0.2, 0, 0.3, 1, 0.4, 0.7, -0.3, 0.2])
    strategy = build_all_strategies({"group_size": 8})[name]
    result = strategy.quantize(ThresholdRequest(values, 4))
    assert result.breakdown.n == len(values)
    assert result.breakdown.mse_total == pytest.approx(np.mean((values-result.restored)**2))
    assert result.breakdown.identity_residual < 1e-15
    if name in ("minmax", "group128_quant"):
        assert result.breakdown.mse_clip == 0


@pytest.mark.parametrize("bits", (4, 8))
def test_aciq_root(bits):
    u = AciqLaplace().optimal_alpha_ratio(bits)
    assert u*np.exp(u) == pytest.approx(12*((1 << (bits-1))-1)**2, rel=1e-13)


def test_group_percentile_excludes_padding_from_thresholds():
    values = [0.25, 0.5, 0.75, 1, 2]
    measured, scales = quantize_groupwise_numpy(values, 4, 4, percentile=0.5)
    assert scales[-1] == 2/7
    assert measured.breakdown.n == len(values)
    assert measured.breakdown.clipped == 2


def test_end_to_end_small_config(tmp_path):
    from pathlib import Path
    import shutil

    import yaml
    from src.config import Config
    from src.sweep import run_a3

    root = Path(__file__).resolve().parents[1]
    design = yaml.safe_load((root/"config.yaml").read_text(encoding="utf-8"))
    design["a3"].update(regime_size=64, outlier_fractions=[.05], outlier_severities=[8])
    design["a3"].pop("trait_snapshot")  # snapshots are not copied into tmp_path
    design["analysis"]["bootstrap_samples"] = 32
    design["fixture_study"]["bins"] = 16
    shutil.copytree(root/"data"/"tv3", tmp_path/"data"/"tv3")
    path = tmp_path/"config.yaml"
    path.write_text(yaml.safe_dump(design), encoding="utf-8")
    config = Config.load(path)
    run_a3(config)
    result = config.path("results")/"a3"/"method_comparison.csv"
    first = result.read_bytes()
    run_a3(config)
    assert result.read_bytes() == first and first.count(b"\n") == 17


def test_one_seed_moves_every_random_stream(tmp_path):
    """Section 5.4 of the assignment: all randomness follows the single top-level seed of config.yaml."""
    from src.config import Config

    text = (Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8")
    written = yaml.safe_load(text)

    def streams(node, path=()):
        for key, value in node.items() if isinstance(node, dict) else ():
            if str(key) == "seed" or str(key).endswith("_seed"):
                yield (*path, key), value
            yield from streams(value, (*path, key))

    def loaded(seed):
        path = tmp_path / f"{seed}.yaml"
        path.write_text(yaml.safe_dump({**written, "seed": seed}), encoding="utf-8")
        return {k: v for k, v in streams(Config.load(path).data) if len(k) > 1}

    original = {k: v for k, v in streams(written) if len(k) > 1}
    assert len(original) > 5
    assert loaded(written["report_seed"]) == original  # the submitted results keep their streams
    moved = loaded(7)
    assert all(moved[k] != original[k] and moved[k] >= 0 for k in original)
