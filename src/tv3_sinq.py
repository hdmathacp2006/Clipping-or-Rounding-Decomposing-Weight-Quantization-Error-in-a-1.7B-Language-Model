"""ThanhVien3 strategy: SINQ128, dual-scale quantization after Sinkhorn balancing.

Based on SINQ (Muller et al., arXiv 2509.22944v4, Algorithm 1), written from the paper; the values the paper does not
print (rounds, clamps, log-scale limits, stopping rule) are those of the authors' code (huawei-csl/SINQ) and live in
``config.yaml`` under ``quantization.sinq``. Differences from the paper's default: groups of 128 instead of 64, FP32
scales, and the inner quantizer is this project's ``quantize_groupwise_asym``, so SINQ128 differs from Group128Asym
by the balancing step alone. Clipping percentiles below 1 are this project's experiment, not part of SINQ.

Not implemented: since 2026-02-19 the authors' code (``kurtosis_threshold`` in ``sinq/optimize.py``, absent from the
paper) skips the balancing of a whole matrix whose kurtosis exceeds 5. Every matrix is balanced here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.ops import is_torch_tensor, ops_for
from src.quantize import ErrorBreakdown, QuantResult, quantize_groupwise_asym
from src.strategy import ClipStrategy, ThresholdRequest

STD_FLOOR = 1e-12  # the authors' guard against a constant row or column in the imbalance ratio


@dataclass(frozen=True, slots=True)
class SinqSettings:
    """Constants of Algorithm 1 (``quantization.sinq`` in ``config.yaml``)."""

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
    """Scales of ``T`` tiles of shape ``N x G`` and the imbalance that led to them.

    ``row`` is ``(T, N, 1)``, ``col`` is ``(T, 1, G)``; ``initial`` and ``best`` are the imbalance of each tile before
    balancing and at the kept round, ``chosen`` is that round (0 = the untouched weights) and ``history`` holds the
    imbalance at the start of every round, ``(rounds, T)``.
    """

    row: Any
    col: Any
    initial: Any
    best: Any
    chosen: Any
    history: list[Any]


@dataclass(frozen=True, slots=True)
class SinqResult:
    """Everything needed to store and restore ``W' = row_scale * (Q - z) * col``."""

    result: QuantResult
    row_scales: Any  # one per group, row-major: r_i * s
    zero_points: Any  # one per group, uint8
    col_scales: Any  # one per column of the matrix
    balance: Balance


def _xp(values: Any) -> Any:
    if is_torch_tensor(values):
        import torch

        return torch
    return np


def _std(values: Any, axis: int) -> Any:
    """Sample standard deviation (n - 1), as ``torch.std`` in the authors' code."""
    if is_torch_tensor(values):
        return values.std(dim=axis, keepdim=True)
    return values.std(axis=axis, ddof=1, keepdims=True)


def _extreme(values: Any, largest: bool) -> Any:
    """Largest or smallest entry of each tile, shape ``(T, 1, 1)``."""
    if is_torch_tensor(values):
        return values.amax(dim=(1, 2), keepdim=True) if largest else values.amin(dim=(1, 2), keepdim=True)
    return values.max(axis=(1, 2), keepdims=True) if largest else values.min(axis=(1, 2), keepdims=True)


def _imbalance(row_std: Any, col_std: Any) -> Any:
    xp = _xp(row_std)
    high = xp.maximum(_extreme(row_std, True), _extreme(col_std, True))
    low = xp.minimum(_extreme(row_std, False), _extreme(col_std, False))
    return high / xp.clip(low, STD_FLOOR, None)


def imbalance(tiles: Any) -> Any:
    """Equation 5: largest over smallest standard deviation among all rows and columns of each tile."""
    return _imbalance(_std(tiles, 2), _std(tiles, 1))


def balance(tiles: Any, settings: SinqSettings = SinqSettings()) -> Balance:
    """Algorithm 1 without the final rounding, on a stack of tiles ``(T, N, G)``.

    Every round measures the row and column standard deviations of the current tile, keeps the scales if the
    imbalance is the lowest so far, then divides rows and columns by ``std / target``, limited to
    ``[step_min, step_max]``. A tile whose imbalance rises stops updating; the kept scales are those of the best round.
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
            # a stopped tile repeats its last scales, so only running tiles can move ``chosen``
            chosen = xp.where(better & (running > 0), xp.full_like(chosen, k), chosen)
            running = xp.where(now > best, xp.zeros_like(running), running)
            best = xp.where(better, now, best)
        step_col = xp.log(xp.clip(col_std / target, s.step_min, s.step_max))
        step_row = xp.log(xp.clip(row_std / target, s.step_min, s.step_max))
        log_col = xp.clip(log_col + running * step_col, s.log_min, s.log_max)
        log_row = xp.clip(log_row + running * step_row, s.log_min, s.log_max)
    return Balance(xp.exp(best_row), xp.exp(best_col), initial[:, 0, 0], best[:, 0, 0], chosen[:, 0, 0], history)


def to_tiles(matrix: Any, group: int) -> Any:
    """``N x M`` matrix to ``(M / G, N, G)``: all rows, G neighbouring columns."""
    rows, columns = matrix.shape
    if columns % group:
        raise ValueError(f"SINQ needs a column count divisible by {group}, got {columns}.")
    tiles = matrix.reshape(rows, columns // group, group)
    return tiles.permute(1, 0, 2) if is_torch_tensor(matrix) else tiles.transpose(1, 0, 2)


def as_matrix(values: Any, group: int) -> Any:
    """A 2-D weight as it is; a flat sample is read as one tile of ``n / G`` rows."""
    if values.ndim == 2:
        return values
    return values.reshape(-1, group)


def _scale_matrices(found: Balance, shape: tuple[int, int]) -> tuple[Any, Any]:
    """Row scales as ``(N, M / G)`` and column scales as ``(M,)``."""
    return found.row[:, :, 0].T, found.col[:, 0, :].reshape(shape[1])


def balanced(matrix: Any, found: Balance, group: int) -> tuple[Any, Any]:
    """``(W / r / t, r * t)`` in the layout of ``matrix``."""
    row, col = _scale_matrices(found, tuple(matrix.shape))
    if is_torch_tensor(matrix):
        spread = row.repeat_interleave(group, dim=1) * col
    else:
        spread = np.repeat(row, group, axis=1) * col
    return matrix / spread, spread


def quantize_sinq(values: Any, bits: int, group_size: int = 128, *, percentile: float = 1.0,
                  settings: SinqSettings = SinqSettings(), found: Balance | None = None) -> SinqResult:
    """Balance each ``N x G`` tile, quantize as Group128Asym, and measure both errors on the original weights.

    A weight is either clipped or rounded, and both errors are multiplied by the same ``r_i t_j``, so
    ``e_clip * e_round = 0`` still holds and the two MSEs add up. Pass ``found`` to reuse the scales in a sweep.
    """
    xp = _xp(values)
    if is_torch_tensor(values):
        matrix = as_matrix(values.detach().to(dtype=xp.float64), group_size)
    else:
        matrix = as_matrix(np.asarray(values, dtype=np.float64), group_size)
    found = found or balance(to_tiles(matrix, group_size), settings)
    scaled, spread = balanced(matrix, found, group_size)
    inner, scales, zero_points = quantize_groupwise_asym(scaled, bits, group_size, percentile=percentile)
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
    """Group-wise asymmetric quantization of a matrix whose rows and columns were first balanced.

    Owner:
        ThanhVien3.

    One large column no longer sets the step of every row: its scale ``t_j`` absorbs it. The price is one extra
    FP32 value per column and at most ``rounds`` passes over the weights before quantizing.
    """

    name: str = "sinq128"
    theoretical_complexity: str = "O(K n)"
    granularity: str = "tile_nx128"

    def __init__(self, group_size: int = 128, settings: SinqSettings = SinqSettings()) -> None:
        """Initialize the balancing constants and the group size."""
        if group_size < 8:
            raise ValueError(f"group_size must be >= 8, got {group_size}.")
        self.group_size = int(group_size)
        self.settings = settings

    def select(self, request: ThresholdRequest) -> float:
        """Balance, then return the mean group half-range of the balanced weights: all the work before rounding."""
        matrix = as_matrix(request.values, self.group_size)
        scaled, _ = balanced(matrix, balance(to_tiles(matrix, self.group_size), self.settings), self.group_size)
        return ops_for(scaled).group_half_range_mean(scaled, self.group_size)

    def quantize_full(self, request: ThresholdRequest) -> SinqResult:
        """Quantize and also return the stored scales, zero-points and the balancing trace."""
        return quantize_sinq(request.values, request.bits, self.group_size, settings=self.settings)

    def quantize_for_storage(self, request: ThresholdRequest) -> tuple[QuantResult, Any, Any, Any]:
        """``(result, scales, zero_points, column_scales)``: what a checkpoint needs to rebuild the weights."""
        full = self.quantize_full(request)
        return full.result, full.row_scales, full.zero_points, full.col_scales

    def quantize(self, request: ThresholdRequest) -> QuantResult:
        """Quantize ``request.values``; a flat sample is read as one ``n/128 x 128`` tile."""
        return self.quantize_full(request).result

    def __repr__(self) -> str:
        """Return an unambiguous representation including group size and rounds."""
        return f"Sinq128(group_size={self.group_size}, rounds={self.settings.rounds})"
