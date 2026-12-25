"""Chạy các thí nghiệm GPU trên Modal (A100 80 GB) và tải bản lưu có SHA-256 về máy.

    python -m modal run scripts/run_modal.py::prepare                                     # tải mô hình, dữ liệu (CPU, một lần)
    python -m modal run scripts/run_modal.py::study --name grids --run-id thu-1 --stage pilot   # chạy thử vài cửa sổ
    python -m modal run scripts/run_modal.py::study --name grids --run-id grids-1 --stage full  # chạy đủ
    python -m modal run scripts/run_modal.py::study --name grids --run-id grids-1 --stage full --fetch  # tải lượt đã xong

    python -m modal run scripts/run_modal.py::cpu_timing --run-id may-chu-1               # đo thời gian CPU trên máy chủ, không dùng GPU

Tên các thí nghiệm nằm trong ``src/gpu/studies.py``. ``run_all.py`` không gọi tệp này: nó chỉ phát lại ``data/saved_runs``.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

import modal

REMOTE_ROOT = PurePosixPath("/root/qwen-a3")
ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/root/qwen-a3")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import Config  # noqa: E402
from src.core.io import sha256_file, write_json  # noqa: E402
from src.gpu.matrix import run_directory  # noqa: E402
from src.gpu.studies import STUDIES  # noqa: E402

CONFIG = Config.load(ROOT / "config.yaml")
SETTINGS = CONFIG["modal"]
REFERENCE = CONFIG["four_methods"]["fp32_reference"]
ASSETS, RUNS = Path("/assets"), Path("/runs")

app = modal.App("numerical-methods-a3-qwen1p7b")
assets = modal.Volume.from_name(SETTINGS["assets_volume"], create_if_missing=True)
runs = modal.Volume.from_name(SETTINGS["runs_volume"], create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install_from_requirements(str(ROOT / "requirements-gpu.txt"))
    .env({"PYTHONPATH": REMOTE_ROOT.as_posix()})
    .add_local_dir(str(ROOT / "src"), (REMOTE_ROOT / "src").as_posix(), ignore=["**/__pycache__/**"])
    .add_local_file(str(ROOT / "config.yaml"), (REMOTE_ROOT / "config.yaml").as_posix())
    .add_local_file(str(ROOT / REFERENCE), (REMOTE_ROOT / REFERENCE).as_posix())
)
resources = {"image": image, "timeout": SETTINGS["timeout_s"], "volumes": {"/assets": assets, "/runs": runs}}


@app.function(**resources, cpu=4, memory=8192, max_containers=1)
def prepare_remote() -> dict:
    """Tải mô hình và văn bản đúng phiên bản trong ``config.yaml`` vào ổ dữ liệu; trả hai bản kê."""
    from src.gpu.checkpoint import prepare_assets
    from src.gpu.texts import prepare_extra

    done = dict(main=prepare_assets(CONFIG, ASSETS), extra=prepare_extra(CONFIG, ASSETS))
    assets.commit()
    return done


@app.local_entrypoint()
def prepare() -> None:
    """Chuẩn bị ổ dữ liệu trên Modal (chỉ dùng CPU)."""
    print(json.dumps(prepare_remote.remote(), indent=2))


@app.function(**resources, cpu=4, memory=16384, max_containers=1)
def tiles_remote(name: str) -> dict[str, bytes]:
    """Cắt một bộ mảnh khỏi checkpoint đã tải."""
    import tempfile

    from src.experiments.block_data import extract_set

    with tempfile.TemporaryDirectory() as work:
        extract_set(CONFIG, name, ASSETS / "model/model.safetensors", Path(work))
        return {path.name: path.read_bytes() for path in Path(work).iterdir()}


@app.local_entrypoint()
def tiles() -> None:
    """Ghi ``data/tiles`` và ``data/tiles_holdout`` nếu chưa có (chỉ dùng CPU)."""
    names = [name for name in ("tiles", "tiles_holdout") if not (CONFIG.path(name) / "parent.json").exists()]
    for name, files in zip(names, tiles_remote.map(names)):
        folder = CONFIG.path(name)
        folder.mkdir(parents=True, exist_ok=True)
        for filename, content in files.items():
            (folder / filename).write_bytes(content)
        print(folder, {filename: len(content) for filename, content in files.items()})


@app.function(**{**resources, "image": image.add_local_dir(str(ROOT / "scripts"), (REMOTE_ROOT / "scripts").as_posix(),
                                                           ignore=["**/__pycache__/**"])}, cpu=8, memory=16384, max_containers=1)
def cpu_timing_remote(run_id: str) -> dict[str, bytes]:
    """Chạy ``save_timing_run.py --controls`` trên một máy chủ không chạy việc khác; trả mọi tệp của lượt đo."""
    subprocess.run([sys.executable, "scripts/save_timing_run.py", "--config", "config.yaml", "--run-id", run_id, "--controls"],
                   cwd=REMOTE_ROOT.as_posix(), check=True)
    folder = Path(REMOTE_ROOT) / "data/saved_runs/timing" / run_id
    return {path.relative_to(folder).as_posix(): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


@app.local_entrypoint()
def cpu_timing(run_id: str) -> None:
    """Đo thời gian CPU trên Modal (không dùng GPU) và ghi vào ``data/saved_runs/timing/<run-id>``."""
    folder = run_directory(CONFIG.path("snapshots") / "timing", run_id)
    if folder.exists():
        raise FileExistsError(f"{folder} already exists")
    for name, content in cpu_timing_remote.remote(run_id).items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(content)
    print(folder)


def provenance(config: Config, manifest: dict) -> dict:
    """Mọi thứ cần để biết một lượt GPU chạy bằng mã nào, dữ liệu nào, phần cứng nào."""
    import importlib.metadata

    import torch

    source = hashlib.sha256()
    for path in sorted((config.root / "src").rglob("*.py")):
        source.update(path.relative_to(config.root).as_posix().encode() + sha256_file(path).encode())
    return dict(config_fingerprint=config.fingerprint, config=config.data, source_sha256=source.hexdigest(), assets=manifest,
                packages={name: importlib.metadata.version(name) for name in ("torch", "transformers", "numpy", "safetensors")},
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)


@app.function(**resources, gpu=SETTINGS["gpu"], cpu=SETTINGS["cpu"], memory=SETTINGS["memory_mib"], max_containers=5)
def study_gpu(name: str, run_id: str, part: str, pilot: bool) -> dict:
    """Chạy một phần của thí nghiệm ``name`` và lưu kết quả lên ổ ``runs`` trước khi trả về."""
    import torch

    from src.gpu.texts import check_assets

    start = time.perf_counter()
    assets.reload()
    chosen = STUDIES[name]
    payload = dict(run_id=run_id, study=name, part=part, pilot=pilot,
                   **provenance(CONFIG, check_assets(CONFIG, ASSETS, chosen.extra_assets)))
    payload.update(chosen.run(CONFIG, ASSETS, part, pilot))
    payload.update(gpu_function_seconds=time.perf_counter() - start, peak_vram_bytes=torch.cuda.max_memory_allocated())
    # Lưu trên ổ trước: máy cục bộ mất mạng thì vẫn lấy lại được bằng --fetch.
    write_json(RUNS / chosen.folder / run_id / ("pilot" if pilot else "full") / f"{part}.json", payload)
    runs.commit()
    return payload


@app.local_entrypoint()
def study(name: str, run_id: str, stage: str = "pilot", fetch: bool = False, only: str = "") -> None:
    """Chạy mọi phần của một thí nghiệm song song rồi ghi bản lưu và bản kê SHA-256.

    ``--fetch`` không dùng GPU, chỉ tải một lượt đã xong. Lượt bị ngắt giữa chừng thì tải các phần đã lưu, và ghi phần thiếu vào
    khóa ``missing`` của bản kê. ``--only phan1,phan2`` chạy nốt các phần thiếu đó và giữ nguyên các phần đã lưu.
    """
    if name not in STUDIES or stage not in ("pilot", "full"):
        raise ValueError(f"name must be one of {sorted(STUDIES)} and stage pilot or full")
    chosen = STUDIES[name]
    folder = run_directory(CONFIG.path("snapshots") / chosen.folder, run_id) / stage
    planned = parts = chosen.parts(CONFIG)
    done: dict[str, str] = {}
    if only:
        parts, saved = only.split(","), json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        done = saved["files"]
        if not set(parts) <= set(saved.get("missing", [])):
            raise ValueError(f"--only takes parts listed as missing: {saved.get('missing', [])}")
    elif folder.exists():
        raise FileExistsError(f"{folder} already exists")
    if fetch:
        stored = {Path(entry.path).stem for entry in runs.listdir(f"{chosen.folder}/{run_id}/{stage}")}
        parts = [part for part in parts if part in stored]
        payloads = [json.loads(b"".join(runs.read_file(f"{chosen.folder}/{run_id}/{stage}/{part}.json"))) for part in parts]
    else:
        payloads = list(study_gpu.starmap([(name, run_id, part, stage == "pilot") for part in parts]))
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    for part, payload in zip(parts, payloads, strict=True):
        payload.update(launcher_sha256=sha256_file(Path(__file__)), checkout_commit=commit or None)
        write_json(folder / f"{part}.json", payload)
    files = {**done, **{f"{p}.json": sha256_file(folder / f"{p}.json") for p in parts}}
    missing = [part for part in planned if f"{part}.json" not in files]
    write_json(folder / "manifest.json", {"files": files,
                                          **({"missing": missing} if missing else {})})
    print(folder, f"{sum(p['gpu_function_seconds'] for p in payloads):.0f} GPU seconds")
