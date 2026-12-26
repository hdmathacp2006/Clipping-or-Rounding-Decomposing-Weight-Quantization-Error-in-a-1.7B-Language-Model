"""Phương án của ThanhVien3 (Phước Hùng): SINQ128, cân bằng hàng và cột rồi mới lượng tử.

Nguồn: SINQ (Müller và cộng sự, arXiv 2509.22944v4), Algorithm 1. Các bước của bài báo trong tệp này:

1. Chia ma trận thành mảnh ``N x G`` (``to_tiles``).
2. Lặp: đo độ lệch chuẩn từng hàng và từng cột, chia cho scale để chúng gần bằng nhau (``balance``).
3. Giữ vòng có độ mất cân bằng thấp nhất, theo Equation 5 (``imbalance``).
4. Lượng tử bất đối xứng từng hàng của mảnh, rồi nhân trả scale: ``W' = r * (Q - z) * t`` (``quantize_sinq``).

Những giá trị bài báo không in (số vòng, giới hạn scale, luật dừng) lấy từ mã của tác giả (huawei-csl/SINQ), ghi ở
``quantization.sinq`` trong ``config.yaml``. Phần nhóm làm khác bài báo: nhóm 128 thay vì 64, scale FP32, bộ lượng tử bên trong là
``quantize_groupwise_asym`` của đồ án nên SINQ128 chỉ khác Group128Asym ở bước cân bằng. Ngưỡng cắt dưới P100 là thí nghiệm của
nhóm, không thuộc SINQ.

Không làm theo: từ 19/02/2026 mã của tác giả (``kurtosis_threshold`` trong ``sinq/optimize.py``, bài báo không nhắc) bỏ qua bước cân
bằng khi kurtosis E[(x - mean)^4]/var² của cả ma trận vượt 5 (Gauss là 3). Ở đây ma trận nào cũng được cân bằng; thí nghiệm
``gpu_output_split`` đo thử riêng luật đó trên mô hình.
Phụ trách: TV3.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.quant.ops import ops_for
from src.quant.ops_base import is_torch_tensor
from src.quant.quantize import ErrorBreakdown, QuantResult, quantize_groupwise_asym
from src.quant.strategy import ClipStrategy, ThresholdRequest


STD_FLOOR = 1e-12  # chặn dưới trong mã của tác giả, phòng hàng hoặc cột là hằng số


@dataclass(frozen=True, slots=True)
class SinqSettings:
    """Các hằng số của Algorithm 1, đọc từ ``quantization.sinq``."""

    rounds: int = 16
    step_min: float = 0.7
    step_max: float = 2.0
    log_min: float = -0.3
    log_max: float = 10.0
    std_min: float = 1e-3
    std_max: float = 1e3
    target_eps: float = 1e-6


@dataclass(frozen=True, slots=True)
class Balance:
    """Scale của ``T`` mảnh ``N x G`` và độ mất cân bằng dẫn tới chúng.

    ``row``: ``(T, N, 1)``; ``col``: ``(T, 1, G)``; ``initial``, ``best``: độ mất cân bằng trước khi cân và ở vòng được giữ;
    ``chosen``: vòng được giữ (0 = không đổi gì); ``history``: độ mất cân bằng đầu mỗi vòng, ``(số vòng, T)``.
    """

    row: Any
    col: Any
    initial: Any
    best: Any
    chosen: Any
    history: list[Any]


@dataclass(frozen=True, slots=True)
class SinqResult:
    """Mọi thứ cần để lưu và khôi phục ``W' = row_scale * (Q - z) * col``."""

    result: QuantResult
    row_scales: Any  # mỗi nhóm một số, theo thứ tự hàng: r_i * s
    zero_points: Any  # mỗi nhóm một số, uint8
    col_scales: Any  # mỗi cột của ma trận một số
    balance: Balance


def _xp(values: Any) -> Any:
    """Mô-đun ``torch`` hoặc ``numpy``, theo kiểu của ``values``."""
    if is_torch_tensor(values):
        import torch

        return torch
    return np


def _std(values: Any, axis: int) -> Any:
    """Độ lệch chuẩn mẫu (chia n - 1), giống ``torch.std`` trong mã của tác giả."""
    if is_torch_tensor(values):
        return values.std(dim=axis, keepdim=True)
    return values.std(axis=axis, ddof=1, keepdims=True)


def _extreme(values: Any, largest: bool) -> Any:
    """Phần tử lớn nhất hoặc nhỏ nhất của mỗi mảnh, dạng ``(T, 1, 1)``."""
    if is_torch_tensor(values):
        return values.amax(dim=(1, 2), keepdim=True) if largest else values.amin(dim=(1, 2), keepdim=True)
    return values.max(axis=(1, 2), keepdims=True) if largest else values.min(axis=(1, 2), keepdims=True)


def _imbalance(row_std: Any, col_std: Any) -> Any:
    """Độ mất cân bằng từ độ lệch chuẩn đã tính của hàng và cột."""
    xp = _xp(row_std)
    high = xp.maximum(_extreme(row_std, True), _extreme(col_std, True))
    low = xp.minimum(_extreme(row_std, False), _extreme(col_std, False))
    return high / xp.clip(low, STD_FLOOR, None)


def imbalance(tiles: Any) -> Any:
    """Equation 5: độ lệch chuẩn lớn nhất chia nhỏ nhất, tính trên mọi hàng và cột của mỗi mảnh."""
    return _imbalance(_std(tiles, 2), _std(tiles, 1))


def balance(tiles: Any, settings: SinqSettings = SinqSettings()) -> Balance:
    """Bước 2 và 3 của Algorithm 1 trên một chồng mảnh ``(T, N, G)``, chưa lượng tử.

    Mỗi vòng đo độ lệch chuẩn của hàng và cột, giữ scale nếu độ mất cân bằng thấp nhất từ trước tới giờ, rồi chia hàng và cột cho
    ``std / target`` (giới hạn trong ``[step_min, step_max]``). Mảnh nào mất cân bằng tăng lên thì dừng; kết quả là scale của vòng tốt nhất.
    """
    xp, s = _xp(tiles), settings
    log_row, log_col = xp.zeros_like(tiles[:, :, :1]), xp.zeros_like(tiles[:, :1, :])
    best_row, best_col = log_row, log_col
    target = best = initial = chosen = running = None
    history = []
    for k in range(s.rounds):
        current = tiles / xp.exp(log_col) / xp.exp(log_row)
        row_std, col_std = _std(current, 2), _std(current, 1)
        now = _imbalance(row_std, col_std)
        history.append(now[:, 0, 0])
        row_std, col_std = xp.clip(row_std, s.std_min, s.std_max), xp.clip(col_std, s.std_min, s.std_max)
        if k == 0:
            target = xp.minimum(_extreme(row_std, False), _extreme(col_std, False)) + s.target_eps
            best, initial, chosen, running = now, now, xp.zeros_like(now), xp.ones_like(now)
        else:
            better = now <= best
            best_row, best_col = xp.where(better, log_row, best_row), xp.where(better, log_col, best_col)
            # mảnh đã dừng lặp lại scale cuối, nên chỉ mảnh còn chạy mới đổi được ``chosen``
            chosen = xp.where(better & (running > 0), xp.full_like(chosen, k), chosen)
            running = xp.where(now > best, xp.zeros_like(running), running)
            best = xp.where(better, now, best)
        step_col = xp.log(xp.clip(col_std / target, s.step_min, s.step_max))
        step_row = xp.log(xp.clip(row_std / target, s.step_min, s.step_max))
        log_col = xp.clip(log_col + running * step_col, s.log_min, s.log_max)
        log_row = xp.clip(log_row + running * step_row, s.log_min, s.log_max)
    return Balance(xp.exp(best_row), xp.exp(best_col), initial[:, 0, 0], best[:, 0, 0], chosen[:, 0, 0], history)


def to_tiles(matrix: Any, group: int) -> Any:
    """Bước 1: ma trận ``N x M`` → ``(M / G, N, G)``, mỗi mảnh gồm mọi hàng và G cột kề nhau."""
    rows, columns = matrix.shape
    if columns % group:
        raise ValueError(f"SINQ needs a column count divisible by {group}, got {columns}.")
    tiles = matrix.reshape(rows, columns // group, group)
    return tiles.permute(1, 0, 2) if is_torch_tensor(matrix) else tiles.transpose(1, 0, 2)


def as_matrix(values: Any, group: int) -> Any:
    """Ma trận giữ nguyên; mẫu một chiều được đọc như một mảnh có ``n / G`` hàng."""
    if values.ndim == 2:
        return values
    return values.reshape(-1, group)


def _scale_matrices(found: Balance, shape: tuple[int, int]) -> tuple[Any, Any]:
    """Scale hàng dạng ``(N, M / G)`` và scale cột dạng ``(M,)``."""
    return found.row[:, :, 0].T, found.col[:, 0, :].reshape(shape[1])


def balanced(matrix: Any, found: Balance, group: int) -> tuple[Any, Any]:
    """``(W / r / t, r * t)``, cùng dạng với ``matrix``."""
    row, col = _scale_matrices(found, tuple(matrix.shape))
    if is_torch_tensor(matrix):
        spread = row.repeat_interleave(group, dim=1) * col
    else:
        spread = np.repeat(row, group, axis=1) * col
    return matrix / spread, spread


def quantize_sinq(values: Any, bits: int, group_size: int = 128, *, percentile: float = 1.0,
                  settings: SinqSettings = SinqSettings(), found: Balance | None = None,
                  step_factors: Any | None = None) -> SinqResult:
    """Bước 4: cân bằng từng mảnh, lượng tử như Group128Asym, đo cả hai sai số trên trọng số gốc.

    Trọng số hoặc bị cắt, hoặc bị làm tròn, và cả hai sai số cùng nhân ``r_i t_j``, nên ``e_clip * e_round = 0`` vẫn đúng và hai MSE vẫn
    cộng lại được. Truyền ``found`` để dùng lại scale đã tính; ``step_factors`` nhân bước của từng nhóm (thí nghiệm ``gpu_grids``).
    """
    xp = _xp(values)
    if is_torch_tensor(values):
        matrix = as_matrix(values.detach().to(dtype=xp.float64), group_size)
    else:
        matrix = as_matrix(np.asarray(values, dtype=np.float64), group_size)
    found = found or balance(to_tiles(matrix, group_size), settings)
    scaled, spread = balanced(matrix, found, group_size)
    inner, scales, zero_points = quantize_groupwise_asym(scaled, bits, group_size, percentile=percentile,
                                                         step_factors=step_factors)
    groups = scaled.reshape(-1, group_size)
    zeros = zero_points.to(xp.float64) if is_torch_tensor(values) else zero_points.astype(np.float64)
    low, high = -zeros * scales, ((1 << bits) - 1 - zeros) * scales
    clipped = xp.minimum(xp.maximum(groups, low[:, None]), high[:, None]).reshape(matrix.shape)
    restored = inner.restored * spread
    e_clip, e_round = (scaled - clipped) * spread, (clipped - inner.restored) * spread
    sums = [float((e_clip**2).sum()), float((e_round**2).sum()), float(2 * (e_clip * e_round).sum()),
            float(((matrix - restored) ** 2).sum())]
    breakdown = ErrorBreakdown(inner.breakdown.n, *sums, inner.breakdown.clipped)
    row, col = _scale_matrices(found, tuple(matrix.shape))
    result = QuantResult(bits, inner.threshold, inner.scale, inner.codes.reshape(values.shape),
                         restored.reshape(values.shape), breakdown)
    return SinqResult(result, row.reshape(-1) * scales, zero_points, col, found)


class Sinq128(ClipStrategy):
    """Lượng tử bất đối xứng theo nhóm sau khi cân bằng hàng và cột.

    Một cột lớn không còn quyết định bước của mọi hàng, vì scale ``t_j`` của nó đã gánh phần đó. Giá phải trả: thêm một số FP32 mỗi cột
    và tối đa ``rounds`` lượt đọc trọng số trước khi lượng tử.
    """

    name: str = "sinq128"
    theoretical_complexity: str = "O(K n)"
    granularity: str = "tile_nx128"

    def __init__(self, group_size: int = 128, settings: SinqSettings = SinqSettings()) -> None:
        """Cỡ nhóm và các hằng số cân bằng."""
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)
        self.settings = settings

    def select(self, request: ThresholdRequest) -> float:
        """Cân bằng rồi trả trung bình nửa khoảng của nhóm: toàn bộ công việc trước khi làm tròn."""
        matrix = as_matrix(request.values, self.group_size)
        scaled, _ = balanced(matrix, balance(to_tiles(matrix, self.group_size), self.settings), self.group_size)
        return ops_for(scaled).group_half_range_mean(scaled, self.group_size)

    def quantize_full(self, request: ThresholdRequest) -> SinqResult:
        """Lượng tử và trả cả scale, zero-point cùng dấu vết cân bằng."""
        return quantize_sinq(request.values, request.bits, self.group_size, settings=self.settings)

    def quantize_for_storage(self, request: ThresholdRequest) -> tuple[QuantResult, Any, Any, Any]:
        """``(kết quả, scales, zero_points, column_scales)``: đủ để ghi checkpoint."""
        full = self.quantize_full(request)
        return full.result, full.row_scales, full.zero_points, full.col_scales

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Lượng tử ``request.values``; mẫu một chiều được đọc như một mảnh ``n/128 x 128``."""
        return self.quantize_full(request).result

    def __repr__(self) -> str:
        """Tên lớp, cỡ nhóm và số vòng."""
        return f"Sinq128(group_size={self.group_size}, rounds={self.settings.rounds})"
