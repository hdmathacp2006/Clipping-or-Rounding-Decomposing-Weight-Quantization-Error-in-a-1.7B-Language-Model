"""Chọn bộ phép toán NumPy hay PyTorch theo kiểu của mảng, để mã lượng tử chỉ viết một lần."""
from __future__ import annotations

from typing import Any

from src.quant.ops_base import ArrayOps, is_torch_tensor
from src.quant.ops_numpy import NUMPY_OPS
from src.quant.ops_torch import TORCH_OPS


def ops_for(value: Any) -> ArrayOps:
    """Bộ phép toán khớp với ``value``."""
    if is_torch_tensor(value):
        return TORCH_OPS
    return NUMPY_OPS
