"""Clip-only and round-only variants must each carry exactly one error source."""
import numpy as np
import pytest

from src.gpu.decompose import source_variants


@pytest.mark.parametrize("bits", (4, 8))
@pytest.mark.parametrize(("method", "percentile"), [("minmax", 1.0), ("group", 1.0), ("group", 0.97), ("group_asym", 0.97),
                                                    ("sinq", 1.0), ("sinq", 0.97)])
def test_single_source_variants_match_decomposition(bits, method, percentile):
    values = np.random.default_rng(11).standard_t(3, size=(48, 64)) * np.geomspace(0.2, 1, 64)
    variants, breakdown = source_variants(values, bits, method, percentile, group_size=32)
    sse = {kind: float(((restored - values) ** 2).sum()) for kind, restored in variants.items()}
    # abs: the bound may differ from the threshold by one ulp.
    tol = dict(rel=1e-10, abs=1e-10 * breakdown.sum_total)
    assert sse["full"] == pytest.approx(breakdown.sum_total, **tol)
    assert sse["clip_only"] == pytest.approx(breakdown.sum_clip, **tol)
    assert sse["round_only"] == pytest.approx(breakdown.sum_round, **tol)
    assert (breakdown.sum_clip > 0) or percentile == 1.0


@pytest.mark.parametrize("method", ("minmax", "group", "group_asym", "sinq"))
def test_numpy_and_torch_give_the_same_variants(method):
    torch = pytest.importorskip("torch")
    values = np.random.default_rng(12).standard_t(3, size=(48, 64)) * np.geomspace(0.2, 1, 64)
    percentile = 1.0 if method == "minmax" else 0.97
    expected, _ = source_variants(values, 4, method, percentile, group_size=32)
    actual, _ = source_variants(torch.from_numpy(values), 4, method, percentile, group_size=32)
    for kind, restored in expected.items():
        np.testing.assert_allclose(actual[kind].numpy(), restored, rtol=1e-10, atol=1e-13)


def test_every_configured_variant_has_a_label_with_an_owner():
    from pathlib import Path

    from src.core.config import Config
    from src.gpu.decompose import run_specs
    from src.reporting.result_rows import source_label

    config = Config.load(Path(__file__).parents[1] / "config.yaml")
    labels = [source_label(s["label"], b, k) for s in run_specs(config) for b in s["bits"] for k in s["kinds"]]
    assert len(set(labels)) == len(labels) == 18
    assert all(config.owner_for(label) for label in labels)
    assert source_label("sinq128_p9975", 4, "clip_only") == "sinq128/INT4/p9975_clip_only"
    assert source_label("group128_p100", 8, "full") == "group128_quant/INT8/p100_full"
    assert source_label("minmax", 4, "full") == "minmax/INT4/full"
