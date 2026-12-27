from pathlib import Path

import numpy as np
import pytest
import yaml

from src.quant.quantize import quantize_groupwise_numpy
from src.quant.strategies import build_all_strategies
from src.quant.strategy import ThresholdRequest


@pytest.mark.parametrize("name", ("minmax", "group128_quant", "group128_asym", "sinq128"))
def test_four_strategies_round_trip(name):
    values = np.array([-2, -0.2, 0, 0.3, 1, 0.4, 0.7, -0.3, 0.2, 0.1, -0.6, 0.5, 0.8, -1.1, 0.05, 0.9])
    strategy = build_all_strategies({"group_size": 8})[name]
    result = strategy.quantize(ThresholdRequest(values, 4))
    assert result.breakdown.n == len(values)
    assert result.breakdown.mse_total == pytest.approx(np.mean((values-result.restored)**2))
    assert result.breakdown.identity_residual < 1e-15
    if name in ("minmax", "group128_quant"):
        assert result.breakdown.mse_clip == 0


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
    from src.core.config import Config
    from src.experiments import fixture

    root = Path(__file__).resolve().parents[1]
    design = yaml.safe_load((root/"config.yaml").read_text(encoding="utf-8"))
    design["a3"].update(regime_size=64)
    design["analysis"]["bootstrap_samples"] = 32
    design["fixture_study"]["bins"] = 16
    shutil.copytree(root/"data"/"tv3", tmp_path/"data"/"tv3")
    path = tmp_path/"config.yaml"
    path.write_text(yaml.safe_dump(design), encoding="utf-8")
    config = Config.load(path)
    fixture.run(config)
    result = config.path("results")/"a3"/"method_comparison.csv"
    first = result.read_bytes()
    fixture.run(config)
    assert result.read_bytes() == first and first.count(b"\n") == 13  # 3 methods x 2 bit widths x 2 cases, and the header


def test_one_seed_moves_every_random_stream(tmp_path):
    """Section 5.4 of the assignment: all randomness follows the single top-level seed of config.yaml."""
    from src.core.config import Config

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


def test_runner_invalidates_state_on_config_change_and_guards_assemble(tmp_path):
    """TV1 runner: changing config invalidates saved progress, and assemble() keeps ket_qua.csv when incomplete."""
    from src.core.config import Config
    from src.pipeline.runner import assemble, finished, mark

    written = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(written), encoding="utf-8")
    cfg = Config.load(cfg_path)

    mark(cfg, {"fixture"})
    assert finished(cfg) == {"fixture"}

    sentinel = "existing-summary\n"
    summary_path = cfg.path("results") / "ket_qua.csv"
    summary_path.write_text(sentinel, encoding="utf-8")
    assert assemble(cfg, {"fixture"}) is False
    assert summary_path.read_text(encoding="utf-8") == sentinel

    cfg_path.write_text(yaml.safe_dump({**written, "seed": written["seed"] + 1}), encoding="utf-8")
    assert finished(Config.load(cfg_path)) == set()


def test_registry_with_needs_resolves_dag_and_listing_includes_all_experiments():
    """TV1 registry & runner: with_needs resolves transitive dependencies and listing() prints every experiment."""
    from src.pipeline.registry import EXPERIMENTS, with_needs
    from src.pipeline.runner import listing

    assert with_needs(["budget"], set()) == ["gpu_matrix", "budget"]
    assert with_needs(["budget"], {"gpu_matrix"}) == ["budget"]
    with pytest.raises(ValueError, match="Không có thí nghiệm"):
        with_needs(["khong_ton_tai"], set())

    table = listing()
    assert all(e.name in table and e.owner in table for e in EXPERIMENTS)


def test_run_log_keeps_the_configuration_and_each_step(tmp_path):
    """results/ holds the log and the configuration of the last run; a partial run is appended to the log."""
    from src.core.config import Config
    from src.pipeline.runner import note, open_log

    source = Path(__file__).resolve().parents[1] / "config.yaml"
    (tmp_path / "khac.yaml").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    config = Config.load(tmp_path / "khac.yaml")
    note(open_log(config, ["a", "b"], fresh=True), "a TV1")
    note(open_log(config, ["b"], fresh=False), "b TV2")
    text = (tmp_path / "results/nhat_ky_chay.txt").read_text(encoding="utf-8")
    assert text.count("Bắt đầu") == 2 and text.index("a TV1") < text.index("chạy lẻ") < text.index("b TV2")
    assert config.fingerprint in text and f"Seed {config['seed']}" in text and str(tmp_path) not in text
    assert (tmp_path / "results/cau_hinh.yaml").read_text(encoding="utf-8") == source.read_text(encoding="utf-8")
    note(open_log(config, ["a"], fresh=True), "a TV1")
    assert (tmp_path / "results/nhat_ky_chay.txt").read_text(encoding="utf-8").count("Bắt đầu") == 1
