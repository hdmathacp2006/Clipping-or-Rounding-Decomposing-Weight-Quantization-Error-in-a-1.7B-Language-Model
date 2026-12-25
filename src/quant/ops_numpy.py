"""Bộ phép toán lượng tử bằng NumPy, dùng cho mọi thí nghiệm CPU."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.quant.ops_base import TensorStats


class NumpyOps:
    """Bản NumPy FP64 của ``ArrayOps``."""

    name: str = "numpy"

    def abs_moments(self, values: Any) -> tuple[float, float]:
        """``(E|x|, max|x|)``; chỉ cấp một mảng tạm FP64 cỡ N."""
        abs_arr = np.abs(np.asarray(values, dtype=np.float64))
        return (float(abs_arr.mean()), float(abs_arr.max())) if abs_arr.size else (0.0, 0.0)

    def stats(self, values: Any) -> TensorStats:
        """``TensorStats`` của một mảng NumPy."""
        arr = np.asarray(values, dtype=np.float64).ravel()
        n = int(arr.size)
        if n == 0:
            return TensorStats(0, 0.0, 0.0, 0.0, 0.0, 0.0)
        abs_arr = np.abs(arr)
        mean_abs = float(np.mean(abs_arr))
        max_abs = float(np.max(abs_arr))
        mean = float(np.mean(arr))
        centered = arr - mean
        var = float(np.mean(centered * centered))
        std = math.sqrt(var) if var > 0.0 else 0.0
        if std > 0.0:
            z = centered / std
            kurtosis = float(np.mean(z * z * z * z) - 3.0)
            outlier_ratio = max_abs / std
        else:
            kurtosis = 0.0
            outlier_ratio = 0.0
        return TensorStats(n, mean_abs, max_abs, std, kurtosis, outlier_ratio)

    def clip_round_int8(
        self,
        values_f64: Any,
        threshold: float,
        qmax: int,
        bias: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Cắt về ``[-threshold, threshold]`` rồi làm tròn; đúng nửa thì về số chẵn."""
        arr = np.asarray(values_f64, dtype=np.float64)
        c = float(threshold)
        if c <= 0.0:
            zeros_f64 = np.zeros_like(arr, dtype=np.float64)
            zeros_i8 = np.zeros_like(arr, dtype=np.int8)
            return zeros_f64, zeros_i8, 1.0
        scale = c / float(qmax)
        clipped = np.clip(arr, -c, c)
        shifted = clipped + float(bias)
        codes = np.clip(np.rint(shifted / scale), -qmax, qmax).astype(np.int8)
        return clipped, codes, scale

    def dequantize_codes(self, codes: Any, scale: float) -> np.ndarray:
        """Giá trị FP64 khôi phục từ mã đối xứng."""
        return np.asarray(codes, dtype=np.float64) * float(scale)

    def abs_histogram(
        self,
        values: Any,
        bins: int,
        chunk_elements: int = 1_048_576,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Histogram của ``|values|``, cộng dồn từng khúc để không tốn RAM."""
        arr = np.asarray(values, dtype=np.float64).ravel()
        if arr.size == 0:
            return np.zeros(bins, dtype=np.float64), np.linspace(0.0, 1.0, bins + 1)
        max_abs = float(np.max(np.abs(arr)))
        if max_abs <= 0.0:
            counts = np.zeros(bins, dtype=np.float64)
            counts[0] = float(arr.size)
            return counts, np.linspace(0.0, 1.0, bins + 1)
        edges = np.linspace(0.0, max_abs, bins + 1, dtype=np.float64)
        counts = np.zeros(bins, dtype=np.float64)
        for start in range(0, arr.size, chunk_elements):
            chunk = np.abs(arr[start : start + chunk_elements])
            h, _ = np.histogram(chunk, bins=edges)
            counts += h.astype(np.float64)
        return counts, edges

    def chunk_error_sums(
        self,
        original: Any,
        clipped: Any,
        restored: Any,
        threshold: float,
    ) -> tuple[int, float, float, float, float, int]:
        """Tổng bình phương sai số cắt, làm tròn, chéo và toàn phần của một khúc."""
        orig = np.asarray(original, dtype=np.float64)
        clip = np.asarray(clipped, dtype=np.float64)
        rest = np.asarray(restored, dtype=np.float64)
        e_clip = orig - clip
        e_round = clip - rest
        e_total = orig - rest
        sum_clip = float(np.sum(e_clip * e_clip, dtype=np.float64))
        sum_round = float(np.sum(e_round * e_round, dtype=np.float64))
        sum_cross = float(2.0 * np.sum(e_clip * e_round, dtype=np.float64))
        sum_total = float(np.sum(e_total * e_total, dtype=np.float64))
        clipped_count = int(np.count_nonzero(np.abs(orig) > float(threshold)))
        return int(orig.size), sum_clip, sum_round, sum_cross, sum_total, clipped_count

    def _group_error_sums(
        self, flat: np.ndarray, clipped_flat: np.ndarray, restored_flat: np.ndarray
    ) -> tuple[int, float, float, float, float, int]:
        """Tổng sai số khi mỗi nhóm có ngưỡng riêng: phần tử bị cắt là phần tử mà bản cắt khác bản gốc."""
        clipping = flat - clipped_flat
        rounding = clipped_flat - restored_flat
        total = flat - restored_flat
        return (
            int(flat.size),
            float(np.sum(clipping**2)),
            float(np.sum(rounding**2)),
            float(2.0 * np.sum(clipping * rounding)),
            float(np.sum(total**2)),
            int(np.count_nonzero(flat != clipped_flat)),
        )

    def pack_int4(self, codes: Any) -> np.ndarray:
        """Ghép hai mã INT4 có dấu vào một byte."""
        flat = np.asarray(codes, dtype=np.int8).ravel()
        if np.any((flat < -7) | (flat > 7)):
            raise ValueError("INT4 codes must lie in [-7, 7].")
        if flat.size % 2 == 1:
            flat = np.concatenate([flat, np.zeros(1, dtype=np.int8)])
        unsigned = (flat.astype(np.int16) + 8).astype(np.uint8)
        lo = unsigned[0::2] & np.uint8(0x0F)
        hi = (unsigned[1::2] & np.uint8(0x0F)) << np.uint8(4)
        return (lo | hi).astype(np.uint8)

    def unpack_int4(self, packed: Any, shape: tuple[int, ...]) -> np.ndarray:
        """Tách byte đã ghép thành mã ``int8`` có dạng ``shape``."""
        raw = np.asarray(packed, dtype=np.uint8).ravel()
        n = int(math.prod(shape))
        out = np.empty(raw.size * 2, dtype=np.int8)
        out[0::2] = (raw & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        out[1::2] = ((raw >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8) - np.int8(8)
        return out[:n].reshape(shape)

    def group_max_abs_mean(self, values: Any, group_size: int) -> float:
        """Trung bình của ``max|x_g|`` trên các nhóm."""
        flat = np.asarray(values, dtype=np.float64).ravel()
        if not flat.size:
            return 0.0
        groups = np.pad(flat, (0, -flat.size % group_size)).reshape(-1, group_size)
        return float(np.max(np.abs(groups), axis=1).mean())

    def group_half_range_mean(self, values: Any, group_size: int) -> float:
        """Trung bình nửa khoảng của nhóm, khoảng luôn chứa 0."""
        flat = np.asarray(values, dtype=np.float64).ravel()
        count = flat.size
        if not count:
            return 0.0
        groups = np.pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        x_min = np.min(groups, axis=1)
        x_max = np.max(groups, axis=1)
        rem = count % group_size
        if rem:
            x_min[-1] = np.min(groups[-1, :rem])
            x_max[-1] = np.max(groups[-1, :rem])
        return float(np.mean(0.5 * (np.maximum(x_max, 0) - np.minimum(x_min, 0))))

    def quantize_groupwise_sym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
        thresholds: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, tuple[int, float, float, float, float, int]]:
        """Lượng tử đối xứng từng nhóm; phần đệm của nhóm cuối không tính vào sai số."""
        if not 0 < percentile <= 1:
            raise ValueError("Group percentile must be in (0, 1]")
        qmax = (1 << (bits - 1)) - 1
        original = np.asarray(values, dtype=np.float64)
        flat = original.ravel()
        count = flat.size
        if count == 0:
            codes = original.astype(np.int8)
            return codes, original, flat, 0.0, 1.0, (0, 0.0, 0.0, 0.0, 0.0, 0)

        groups = np.pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        if thresholds is not None:
            thresh_arr = np.asarray(thresholds, dtype=np.float64).ravel()
            if thresh_arr.size != groups.shape[0]:
                raise ValueError(
                    f"Expected {groups.shape[0]} group thresholds, got {thresh_arr.size}."
                )
            clipped = np.clip(groups, -thresh_arr[:, None], thresh_arr[:, None])
        elif percentile == 1:
            thresh_arr = np.max(np.abs(groups), axis=1)
            clipped = groups
        else:
            thresh_arr = np.quantile(np.abs(groups), percentile, axis=1)
            remainder = count % group_size
            if remainder:
                thresh_arr[-1] = np.quantile(np.abs(groups[-1, :remainder]), percentile)
            clipped = np.clip(groups, -thresh_arr[:, None], thresh_arr[:, None])

        scales = np.where(thresh_arr > 0.0, thresh_arr / qmax, 1.0)
        group_codes = np.clip(np.rint(clipped / scales[:, None]), -qmax, qmax).astype(np.int8)
        codes = group_codes.ravel()[:count].reshape(original.shape)
        restored = (group_codes * scales[:, None]).ravel()[:count].reshape(original.shape)
        clipped_values = clipped.ravel()[:count]
        sums = self._group_error_sums(flat, clipped_values, restored.ravel())
        return codes, restored, scales, float(thresh_arr.mean()), float(scales.mean()), sums

    @staticmethod
    def _asym_range(groups: np.ndarray, count: int, percentile: float) -> tuple[np.ndarray, np.ndarray]:
        """Hai đầu ``(x_min, x_max)`` của từng nhóm, luôn chứa 0; ``percentile < 1`` cắt đều hai phía.

        Nhóm cuối có thể thiếu phần tử (``count`` không chia hết), nên phần đệm 0 của nó không được tính.
        """
        x_min, x_max = groups.min(axis=1), groups.max(axis=1)
        remainder = count % groups.shape[1]
        if remainder:
            tail = groups[-1, :remainder]
            x_min[-1], x_max[-1] = tail.min(), tail.max()
        if percentile < 1.0:
            tail_mass = (1.0 - percentile) / 2.0
            probabilities = [tail_mass, 1.0 - tail_mass]
            x_min, x_max = np.quantile(groups, probabilities, axis=1)
            if remainder:
                x_min[-1], x_max[-1] = np.quantile(tail, probabilities)
        return np.minimum(x_min, 0.0), np.maximum(x_max, 0.0)

    def quantize_groupwise_asym(
        self,
        values: Any,
        bits: int,
        group_size: int,
        *,
        percentile: float = 1.0,
        step_factors: Any | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, tuple[int, float, float, float, float, int]]:
        """Lượng tử bất đối xứng từng nhóm lên mã ``[0, 2^b - 1]`` với zero-point nguyên.

        ``step_factors`` (mỗi nhóm một số, mặc định không dùng) nhân bước trước khi tính zero-point; thí nghiệm ``gpu_grids`` dùng nó.
        """
        if bits not in (4, 8):
            raise ValueError(f"Unsupported bit-width {bits}; expected 4 or 8.")
        if not 0.0 <= percentile <= 1.0:
            raise ValueError("Percentile must be in [0, 1]")
        u_max = float((1 << bits) - 1)
        original = np.asarray(values, dtype=np.float64)
        flat = original.ravel()
        count = flat.size
        if count == 0:
            codes = original.astype(np.uint8)
            return codes, original, flat, codes, 0.0, 1.0, (0, 0.0, 0.0, 0.0, 0.0, 0)

        groups = np.pad(flat, (0, -count % group_size)).reshape(-1, group_size)
        x_min, x_max = self._asym_range(groups, count, percentile)
        span = x_max - x_min
        scales = np.where(span > 0.0, span / u_max, 1.0)
        if step_factors is not None:
            scales = scales * step_factors
        zero_points = np.clip(np.rint(-x_min / scales), 0.0, u_max)
        zp_u8 = zero_points.astype(np.uint8)

        q_low = -zero_points[:, None] * scales[:, None]
        q_high = (u_max - zero_points[:, None]) * scales[:, None]
        clipped_groups = np.clip(groups, q_low, q_high)
        group_codes = np.clip(
            np.rint(clipped_groups / scales[:, None] + zero_points[:, None]), 0.0, u_max
        ).astype(np.uint8)
        codes = group_codes.ravel()[:count].reshape(original.shape)
        restored_groups = (group_codes.astype(np.float64) - zero_points[:, None]) * scales[:, None]
        restored = restored_groups.ravel()[:count].reshape(original.shape)

        clipped_flat = clipped_groups.ravel()[:count]
        sums = self._group_error_sums(flat, clipped_flat, restored.ravel())
        return (
            codes,
            restored,
            scales,
            zp_u8,
            float(np.mean(0.5 * span)),
            float(np.mean(scales)),
            sums,
        )


NUMPY_OPS = NumpyOps()
