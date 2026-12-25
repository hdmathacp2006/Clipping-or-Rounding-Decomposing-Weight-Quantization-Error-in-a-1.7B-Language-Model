"""Lượt đo bốn phương án: đủ ô, đúng ngưỡng, và INT8 chạy thật nhân ra đúng trọng số khôi phục."""
from pathlib import Path

import numpy as np
import pytest

from src.core.config import Config
from src.gpu.four_methods import jobs_of, key, read_key, weight_job
from src.gpu.variants import restore

CONFIG = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
W = np.random.default_rng(5).standard_t(4, size=(64, 256))


def test_plan_fills_every_missing_cell():
    """69 lượt, không trùng; tên biến thể đọc ngược lại được."""
    plan = jobs_of(CONFIG)
    names = [name for jobs in plan.values() for name in jobs]
    assert len(names) == len(set(names)) == 69
    assert all(read_key(name) == job for jobs in plan.values() for name, job in jobs.items())
    assert sum("/grid_" in name for name in names) == 5 * 8


def test_minmax_threshold_is_the_quantile_of_the_whole_matrix():
    """MinMax ở phân vị p: không trọng số nào vượt ngưỡng, và ngưỡng đúng là phân vị của |W|."""
    clipped = weight_job(CONFIG, "minmax", 4, "clip_only", 0.97)(0, "w", W)
    assert abs(clipped).max() == pytest.approx(np.quantile(abs(W), 0.97), rel=1e-12)
    assert np.array_equal(restore(CONFIG, "minmax", W, 4), restore(CONFIG, "minmax", W, 4, percentile=1.0))
    assert abs(restore(CONFIG, "minmax", W, 4, factors=[1.02])).max() == pytest.approx(1.02 * abs(W).max(), rel=1e-6)


@pytest.mark.parametrize("name", [key(m, b, k, 0.9975) for m in ("minmax", "group128_asym") for b in (4, 8)
                                  for k in ("full", "clip_only", "round_only")]
                         + [key("minmax", 4, "grid_701", 0.9895), key("sinq128", 8, "grid_702", 1.0)])
def test_every_kind_of_job_runs_on_torch(name):
    """Mã chạy trên GPU cho cùng trọng số với NumPy."""
    torch = pytest.importorskip("torch")
    job = read_key(name)
    actual = weight_job(CONFIG, **job)(0, "w", torch.as_tensor(W)).numpy()
    if not job["kind"].startswith("grid_"):
        assert actual == pytest.approx(weight_job(CONFIG, **job)(0, "w", W), abs=1e-9)
    assert 0 < ((actual - W) ** 2).mean() < (W**2).mean()


def test_int8_layer_multiplies_the_restored_weight():
    """Lớp INT8 giữ mã trên thiết bị, kết quả khớp phép nhân với trọng số khôi phục."""
    torch = pytest.importorskip("torch")
    from src.gpu.formats import int8_linear

    layer, x = int8_linear(CONFIG, torch.as_tensor(W)), torch.randn(3, 256, generator=torch.Generator().manual_seed(1))
    expected = x.double() @ torch.as_tensor(restore(CONFIG, "group128_quant", W, 8)).T
    assert layer.codes.dtype == torch.int8 and layer.codes.nbytes == W.size
    assert (layer(x.to(torch.bfloat16)).double() - expected).norm() / expected.norm() < 0.02
