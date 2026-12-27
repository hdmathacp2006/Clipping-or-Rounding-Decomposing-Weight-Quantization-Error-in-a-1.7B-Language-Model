"""Đọc ``config.yaml``, kiểm tra các mục bắt buộc và tính mã băm SHA-256 của cấu hình."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REQUIRED_SECTIONS = (
    "seed",
    "owners",
    "model",
    "dataset",
    "quantization",
    "evaluation",
    "analysis",
    "modal",
    "paths",
)


def validate_schema(raw: dict[str, Any]) -> None:
    """Báo ``ValueError`` nếu ``raw`` thiếu mục bắt buộc hoặc có tham số cốt lõi sai kiểu."""
    missing = [key for key in REQUIRED_SECTIONS if key not in raw]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")
    if not isinstance(raw["seed"], int):
        raise ValueError("Config 'seed' must be an integer.")
    bits = raw["quantization"].get("bits", [])
    if not bits or any(not isinstance(b, int) or b < 2 for b in bits):
        raise ValueError("Config 'quantization.bits' must contain integers >= 2.")
    sizes = raw["analysis"].get("complexity_sizes", [])
    if len(sizes) < 4:
        raise ValueError("Config 'analysis.complexity_sizes' must have at least 4 sizes.")
    owners = raw["owners"]
    if not isinstance(owners, dict) or not owners:
        raise ValueError("Config 'owners' must map each method name to an owner.")


def apply_master_seed(raw: dict[str, Any]) -> None:
    """Dời mọi seed của cấu hình đi ``seed - report_seed`` (sửa ngay trên ``raw``).

    Các khóa ``seed``, ``first_seed`` và ``*_seed`` trong từng mục đặt tên cho những dòng số ngẫu nhiên riêng (bootstrap, ngoại lai
    tổng hợp, đầu vào thử...). Giá trị ghi sẵn ứng với ``report_seed`` của bản nộp; đổi một khóa ``seed`` ở đầu tệp thì mọi dòng
    cùng đổi. ``shuffle_seeds`` giữ nguyên vì các hoán vị đó đã chạy trên GPU và nằm trong lượt đã lưu.
    """
    offset = raw["seed"] - raw.get("report_seed", raw["seed"])

    def visit(node: Any) -> None:
        """Đi hết cây cấu hình và cộng độ dời vào mọi khóa seed."""
        if isinstance(node, dict):
            for key, value in node.items():
                if str(key) == "seed" or str(key).endswith("_seed"):
                    node[key] = (value + offset) % 2**32
                else:
                    visit(value)

    for section in raw.values():
        visit(section)


def compute_fingerprint(raw: dict[str, Any]) -> str:
    """SHA-256 (64 ký tự hex) của cấu hình; cùng nội dung thì cùng mã, không phụ thuộc thứ tự khóa."""
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True, slots=True)
class Config:
    """Cấu hình thí nghiệm, không sửa được sau khi đọc.

    ``root``: thư mục chứa ``config.yaml``. ``data``: nội dung đã kiểm tra. ``fingerprint``: SHA-256 của ``data``.
    ``text``: nguyên văn tệp đã đọc, để ``run_all.py`` chép vào ``results/``.
    """

    root: Path
    data: dict[str, Any]
    fingerprint: str
    text: str = ""

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Đọc, kiểm tra và băm tệp cấu hình ở ``path``."""
        resolved = Path(path).resolve()
        text = resolved.read_text(encoding="utf-8")
        raw = yaml.safe_load(text)
        if not isinstance(raw, dict):
            raise ValueError(f"Config file {resolved} must contain a YAML mapping.")
        validate_schema(raw)
        apply_master_seed(raw)
        return cls(root=resolved.parent, data=raw, fingerprint=compute_fingerprint(raw), text=text)

    def __getitem__(self, key: str) -> Any:
        """Một mục cấp cao nhất của cấu hình, ví dụ ``config["quantization"]``."""
        return self.data[key]

    def path(self, name: str) -> Path:
        """Đường dẫn đầy đủ của ``config["paths"][name]``, tính từ thư mục gốc của repo."""
        raw_path = Path(self.data["paths"][name])
        if raw_path.is_absolute():
            raise ValueError(f"Absolute path not permitted in config['paths']['{name}'].")
        return (self.root / raw_path).resolve()

    def owner_for(self, method_name: str) -> str:
        """Thành viên phụ trách một phương án, ví dụ ``minmax`` → ``ThanhVien1``."""
        base = method_name.split("@", 1)[0].split("/", 1)[0].removesuffix("_int4").removesuffix("_int8")
        return str(self.data["owners"][base])

    def target_tensor_names(self) -> tuple[str, ...]:
        """Tên 196 ma trận được lượng tử, xếp theo tầng rồi theo phép chiếu."""
        layers = int(self.data["model"]["layers"])
        projections = self.data["model"]["projections"]
        names: list[str] = []
        for idx in range(layers):
            for group, projs in projections.items():
                for proj in projs:
                    names.append(f"model.layers.{idx}.{group}.{proj}.weight")
        return tuple(names)
