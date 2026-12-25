"""Kernel INT4 thật và phép đo độ nhạy, kiểm trên CPU trước khi tốn giờ GPU (cần PyTorch)."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.core.config import Config  # noqa: E402
from src.gpu.int4_kernel import int4_linear, kernel_parts  # noqa: E402
from src.gpu.sensitivity import columns, project, summarise, weight_errors  # noqa: E402
from src.gpu.variants import GROUP_METHODS, restore  # noqa: E402

CONFIG = Config.load(Path(__file__).resolve().parents[1] / "config.yaml")
RNG = np.random.default_rng(5)
W = torch.as_tensor(RNG.normal(size=(64, 512)) * 0.02 * np.exp(0.5 * RNG.normal(size=512)))


@pytest.mark.parametrize("method", GROUP_METHODS)
def test_kernel_layout_restores_the_same_weight(method):
    """``[s (q - 8) + o] t`` bằng đúng trọng số khôi phục mà phần còn lại của đồ án dùng."""
    codes, scales, offsets, col = kernel_parts(CONFIG, method, W)
    assert int(codes.min()) >= 0 and int(codes.max()) <= 15
    spread = lambda values: values.repeat_interleave(128, dim=1)
    restored = spread(scales) * (codes.to(torch.float64) - 8) + spread(offsets)
    restored = restored if col is None else restored * col
    assert torch.allclose(restored, restore(CONFIG, method, W, 4), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("method", GROUP_METHODS)
def test_packed_multiplication_matches_the_restored_weight(method):
    """Nhân bằng kernel đóng gói khớp ``W' x`` tới mức làm tròn FP32."""
    x = torch.as_tensor(RNG.normal(size=(3, 7, 512)), dtype=torch.float32)
    try:
        out = int4_linear(CONFIG, method, W, torch.float32)(x)
    except (RuntimeError, NotImplementedError) as error:
        pytest.skip(f"no packed INT4 kernel for the CPU in this PyTorch: {error}")
    expected = x.double() @ restore(CONFIG, method, W, 4).T
    assert out.shape == (3, 7, 64) and float((out - expected).norm() / expected.norm()) < 2e-6


def test_projection_equals_the_weight_gradient():
    """``s = <Σ_t g_t x_tᵀ, δ>`` bằng đạo hàm theo hướng ``δ`` mà autograd tính trên trọng số."""
    weight = W[:8, :16].clone().requires_grad_(True)
    x, target = torch.as_tensor(RNG.normal(size=(1, 5, 16))), torch.tensor([1, 0, 7, 3, 3])
    delta = torch.as_tensor(RNG.normal(size=(8 * 16, 2)))
    y = x @ weight.T
    y.retain_grad()
    torch.nn.functional.cross_entropy(y[0], target, reduction="sum").backward()
    assert torch.allclose(project(y.grad, x, delta)[0], weight.grad.reshape(-1) @ delta, rtol=1e-10)


def test_sampled_labels_give_the_curvature():
    """½E[s²] với nhãn bốc từ mô hình bằng số hạng bậc hai của ΔNLL kỳ vọng (mô hình softmax tuyến tính, bậc một bằng 0)."""
    logits, delta = torch.as_tensor(RNG.normal(size=(1, 6))), 0.02 * torch.as_tensor(RNG.normal(size=6))
    p = logits.softmax(-1)[0]
    draws = torch.multinomial(p, 200_000, replacement=True, generator=torch.Generator().manual_seed(1))
    s = (p - torch.nn.functional.one_hot(draws, 6)) @ delta
    exact = float((p * (logits.log_softmax(-1) - (logits + delta).log_softmax(-1))[0]).sum())
    assert float((s**2).mean()) / 2 == pytest.approx(exact, rel=0.03)


def test_error_sources_add_up_and_moments_keep_their_cross_terms():
    """``clip + round`` là đúng ``W' - W``; mô-men giữ tích chéo nên tính được số hạng bậc hai của tổng."""
    errors, names = weight_errors(CONFIG, W), columns(CONFIG)
    assert errors.shape == (W.numel(), len(names)) and len(names) == 12
    at = {(c["label"], c["source"]): i for i, c in enumerate(names)}
    total = errors[:, at["sinq128_p100", "clip"]] + errors[:, at["sinq128_p100", "round"]]
    assert torch.allclose(total.reshape(W.shape), restore(CONFIG, "sinq128", W, 4) - W, atol=1e-14)
    assert float(errors[:, at["group128_p100", "clip"]].abs().max()) < 1e-15
    scores = RNG.normal(size=(9, 3, 4))
    out = summarise({"true": [scores[:4], scores[4:]], "sampled": [scores]})
    moments = np.array(out["moments"])
    assert moments[2][0, 0] + 2 * moments[2][0, 1] + moments[2][1, 1] == pytest.approx(((scores[:, 2, 0] + scores[:, 2, 1]) ** 2).sum())
    assert np.allclose(out["window_true"], scores.sum(1)) and np.allclose(out["first"], scores.sum(0))
