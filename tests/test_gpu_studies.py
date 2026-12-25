"""Phần toán của bốn thí nghiệm GPU, kiểm trên CPU bằng NumPy (và PyTorch nếu có)."""
from pathlib import Path

import numpy as np
import pytest

from src.core.config import Config
from src.gpu.output_split import kurtosis, model_jobs, permuted_balance, split_output_error
from src.gpu.studies import STUDIES
from src.gpu.variants import GROUP_METHODS, balance_of, permute_in_tiles, restore, step_factors, tile_orders

CONFIG = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
RNG = np.random.default_rng(3)
W = RNG.normal(size=(64, 256)) * np.exp(RNG.normal(size=256))


def test_output_error_splits_into_three_parts():
    """tr(E G Eᵀ) = độ lớn + chỗ đặt + tương quan, và bằng Σ||E x||² tính thẳng từ đầu vào."""
    x = RNG.normal(size=(500, 256)) @ RNG.normal(size=(256, 256))
    error = W - restore(CONFIG, "sinq128", W, 4)
    parts = split_output_error(error, x.T @ x)
    assert parts["size"] + parts["place"] + parts["correlation"] == pytest.approx(parts["total"], rel=1e-12)
    assert parts["total"] == pytest.approx(((x @ error.T) ** 2).sum(), rel=1e-10)


def test_uncorrelated_equal_inputs_leave_only_the_size_part():
    """Đầu vào cùng năng lượng và không tương quan thì sai số đầu ra chỉ còn phần độ lớn."""
    parts = split_output_error(W, 3.0 * np.eye(256))
    assert parts["size"] == pytest.approx(parts["total"]) and abs(parts["place"]) < 1e-6 * parts["total"]


def test_permuting_the_error_keeps_its_size_and_stays_inside_tiles():
    """Đối chứng error_perm: MSE giữ nguyên, mỗi cột sai số vẫn ở trong mảnh của nó."""
    error = W - restore(CONFIG, "sinq128", W, 4)
    orders = tile_orders(2, 128, 601, 5)
    moved = permute_in_tiles(error, orders, 128)
    assert np.sort((moved**2).sum(0)[:128]) == pytest.approx(np.sort((error**2).sum(0)[:128]), rel=1e-15)
    assert (moved**2).sum() == pytest.approx((error**2).sum(), rel=1e-14) and not np.array_equal(moved, error)
    assert np.array_equal(orders, tile_orders(2, 128, 601, 5)) and not np.array_equal(orders, tile_orders(2, 128, 602, 5))


def test_permuted_column_scales_keep_their_values():
    """Đối chứng scale_perm chỉ đổi chỗ scale cột; scale đúng chỗ cho lại đúng SINQ128."""
    found = balance_of(CONFIG, W)
    moved = permuted_balance(found, tile_orders(2, 128, 601, 0))
    assert np.array_equal(np.sort(moved.col, axis=2), np.sort(found.col, axis=2)) and moved.row is found.row
    assert np.array_equal(restore(CONFIG, "sinq128", W, 4, found=found), restore(CONFIG, "sinq128", W, 4))
    assert ((W - restore(CONFIG, "sinq128", W, 4, found=moved)) ** 2).sum() > ((W - restore(CONFIG, "sinq128", W, 4)) ** 2).sum()


@pytest.mark.parametrize("method", GROUP_METHODS)
def test_step_factor_one_is_the_original_grid(method):
    """Hệ số 1 cho lại đúng phương án gốc; hệ số khác 1 đổi lưới nhưng MSE chỉ nhích ít."""
    base = restore(CONFIG, method, W, 4)
    assert np.array_equal(restore(CONFIG, method, W, 4, factors=np.ones(W.size // 128)), base)
    factors = step_factors(W.size // 128, (1.0, 1.02), 701, 0, W)
    other = restore(CONFIG, method, W, 4, factors=factors)
    ratio = ((W - other) ** 2).sum() / ((W - base) ** 2).sum()
    assert not np.array_equal(other, base) and 0.95 < ratio < 1.08


def test_kurtosis_is_not_the_excess_one():
    """Gauss cho 3, giống hàm trong mã của tác giả SINQ."""
    assert kurtosis(RNG.normal(size=(1000, 256))) == pytest.approx(3, abs=0.05)


def test_registry_and_jobs():
    """Mỗi thí nghiệm có ít nhất một phần; các biến thể của output_split có đủ đối chứng."""
    assert {"output_split", "grids", "thresholds", "four_methods", "formats"} <= set(STUDIES)
    assert all(study.parts(CONFIG) for study in STUDIES.values())
    assert len(model_jobs(CONFIG)) == 3 + 2 * len(CONFIG["output_split"]["permutation_seeds"])


@pytest.mark.parametrize("method", GROUP_METHODS)
def test_torch_gives_the_same_weights(method):
    """Mã chạy trên GPU khớp bản NumPy, kể cả khi nhân bước và đảo cột."""
    torch = pytest.importorskip("torch")
    t = torch.as_tensor(W)
    factors = step_factors(W.size // 128, (1.0, 1.02), 701, 0, W)
    same = restore(CONFIG, method, t, 4, factors=step_factors(W.size // 128, (1.0, 1.02), 701, 0, t)).numpy()
    assert same == pytest.approx(restore(CONFIG, method, W, 4, factors=factors), abs=1e-9)
    orders = tile_orders(2, 128, 601, 0)
    assert np.array_equal(permute_in_tiles(t, orders, 128).numpy(), permute_in_tiles(W, orders, 128))
    moved = restore(CONFIG, "sinq128", t, 4, found=permuted_balance(balance_of(CONFIG, t), orders)).numpy()
    assert moved == pytest.approx(restore(CONFIG, "sinq128", W, 4, found=permuted_balance(balance_of(CONFIG, W), orders)), abs=1e-9)
