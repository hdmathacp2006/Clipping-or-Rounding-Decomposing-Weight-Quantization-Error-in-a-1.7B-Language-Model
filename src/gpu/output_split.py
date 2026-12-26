"""Vì sao SINQ128 có sai số đầu ra thấp hơn Group128Asym dù MSE trọng số ở nhiều ma trận cao hơn?

Với sai số trọng số ``E`` và ``G = Σ x xᵀ`` của đầu vào thật, đặt ``a_j = Σ_i E_ij²`` (sai số dồn vào cột j) và ``g_j = G_jj`` (năng lượng
đầu vào j). Sai số đầu ra tách đúng thành ba phần:

    tr(E G Eᵀ) = ḡ Σ a_j  +  Σ (g_j - ḡ) a_j  +  Σ_{j≠k} G_jk (EᵀE)_jk
                 độ lớn      chỗ đặt             tương quan

Phép tách này là của nhóm, không phải một bước trong bài SINQ. Sau đó hai đối chứng chạy trên mô hình:

* ``error_perm``: giữ nguyên ma trận sai số của SINQ128 nhưng đảo cột của nó trong từng mảnh. MSE không đổi một bit nào, chỉ mất chỗ đặt.
* ``scale_perm``: đảo scale cột rồi lượng tử lại. Scale vẫn cùng phân bố nhưng không còn khớp với cột của nó.

``kurtosis_gate`` thử luật thêm trong mã của tác giả (bài báo không có): ma trận có kurtosis > 5 thì không cân bằng.
Chạy: ``modal run scripts/run_modal.py::study --name output_split --run-id <id> --stage pilot|full``
Phụ trách: TV3.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import Config
from src.gpu.scorer import Scorer
from src.gpu.variants import GROUP_METHODS, balance_of, permute_in_tiles, restore, tile_orders
from src.quant.tv3_sinq import Balance


def split_output_error(error: Any, gram: Any) -> dict[str, float]:
    """Ba phần ``size``, ``place``, ``correlation`` của ``tr(E G Eᵀ)``, và ``total`` tính thẳng để đối chiếu."""
    column = (error * error).sum(0)
    energy = gram.diagonal()
    size = float(energy.mean() * column.sum())
    diagonal = float((energy * column).sum())
    total = float(((error @ gram) * error).sum())
    return dict(size=size, place=diagonal - size, correlation=total - diagonal, total=total)


def kurtosis(values: Any) -> float:
    """``E[(x - mean)^4] / var²`` của cả ma trận (Gauss là 3), như ``kurtosis`` trong mã của tác giả SINQ."""
    centred = values - values.mean()
    square = centred * centred
    return float((square * square).mean() / square.mean() ** 2)


def permuted_balance(found: Balance, orders: np.ndarray) -> Balance:
    """Cùng scale hàng, còn scale cột bị đảo trong từng mảnh theo ``orders``."""
    col = found.col
    if isinstance(col, np.ndarray):
        shuffled = np.take_along_axis(col, orders[:, None, :], axis=2)
    else:
        import torch

        shuffled = torch.gather(col, 2, torch.as_tensor(orders, device=col.device)[:, None, :])
    return Balance(found.row, shuffled, found.initial, found.best, found.chosen, found.history)


def split_tables(config: Config, scorer: Scorer) -> list[dict]:
    """Ba phần sai số đầu ra của ba phương án theo nhóm, trên cả 196 ma trận, và kurtosis của ma trận.

    Token đầu mỗi cửa sổ có kích hoạt lớn bất thường nên được tính riêng (``first``); mọi vị trí còn lại là ``rest``.
    """
    from src.gpu.threshold_mechanism import input_grams

    bits = int(config["output_split"]["bits"])
    grams = input_grams(scorer.torch, scorer.qwen, scorer.batches, scorer.names)
    rows = []
    for _, name, w in scorer.weights():
        shape = kurtosis(w)
        for method in GROUP_METHODS:
            error = w - restore(config, method, w, bits)
            row = dict(tensor=name, method=method, n=w.numel(), sse=float((error**2).sum()), kurtosis=shape)
            for part in ("first", "rest"):
                row.update({f"{part}_{k}": v for k, v in split_output_error(error, grams[name][part]).items()})
                row[f"{part}_signal"] = float(((w @ grams[name][part]) * w).sum())
            rows.append(row)
    return rows


def model_jobs(config: Config) -> dict[str, Any]:
    """Các biến thể chấm trên mô hình: hai phương án gốc, hai loại đối chứng cho mỗi seed, và luật kurtosis."""
    settings, group = config["output_split"], int(config["quantization"]["group_size"])
    bits = int(settings["bits"])

    def error_perm(seed: int):
        """Đối chứng đảo cột của ma trận sai số."""
        def job(index: int, _name: str, w: Any) -> Any:
            """Trọng số gốc trừ đi sai số đã đảo cột."""
            orders = tile_orders(w.shape[1] // group, group, seed, index)
            return w - permute_in_tiles(w - restore(config, "sinq128", w, bits), orders, group)
        return job

    def scale_perm(seed: int):
        """Đối chứng đảo scale cột."""
        def job(index: int, _name: str, w: Any) -> Any:
            """SINQ128 với scale cột đặt sai chỗ."""
            orders = tile_orders(w.shape[1] // group, group, seed, index)
            return restore(config, "sinq128", w, bits, found=permuted_balance(balance_of(config, w), orders))
        return job

    def gate(_index: int, _name: str, w: Any) -> Any:
        """Luật của mã tác giả: kurtosis cao thì bỏ bước cân bằng."""
        method = "group128_asym" if kurtosis(w) > float(settings["kurtosis_threshold"]) else "sinq128"
        return restore(config, method, w, bits)

    plain = lambda method: lambda _index, _name, w: restore(config, method, w, bits)
    seeds = [int(s) for s in settings["permutation_seeds"]]
    return {"group128_asym": plain("group128_asym"), "sinq128": plain("sinq128"),
            **{f"error_perm_{s}": error_perm(s) for s in seeds}, **{f"scale_perm_{s}": scale_perm(s) for s in seeds},
            "kurtosis_gate": gate}


def parts(_config: Config) -> list[str]:
    """Một container là đủ."""
    return ["output_split"]


def run_part(config: Config, assets_root: Path, _part: str, pilot: bool) -> dict[str, Any]:
    """Bảng ba phần của 196 ma trận và điểm của các biến thể."""
    scorer = Scorer(config, assets_root, pilot)
    return dict(split=split_tables(config, scorer), evaluation=scorer.measure(model_jobs(config)))
