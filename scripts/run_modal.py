"""Modal cloud provisioning for A100-80GB Qwen3-1.7B stages (PyTorch-only)."""
from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

import modal

REMOTE_ROOT = PurePosixPath("/root/qwen-a3")
ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/root/qwen-a3")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.checkpoint import prepare_assets
from src.config import Config
from src.matrix import ExperimentRunner, run_directory
from src.io import read_json, verify_inventory
from src.strategies import STRATEGY_NAMES, Group128Asym

CONFIG = Config.load(ROOT / "config.yaml")
SETTINGS = CONFIG["modal"]
ASSETS_MOUNT = "/assets"
RUNS_MOUNT = "/runs"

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
)
resources = {
    "image": image,
    "cpu": SETTINGS["cpu"],
    "memory": SETTINGS["memory_mib"],
    "timeout": SETTINGS["timeout_s"],
    "volumes": {ASSETS_MOUNT: assets, RUNS_MOUNT: runs},
}


@app.function(**resources, max_containers=1)
def prepare_remote() -> str:
    """Download pinned Qwen3-1.7B weights and WikiText-2 parquet on Modal."""
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    manifest = prepare_assets(config, Path(ASSETS_MOUNT))
    assets.commit()
    return str(manifest["model_revision"])


@app.function(**resources, max_containers=1)
def export_remote(run_id: str) -> list[str]:
    """Finalize SHA-256 snapshot manifest on Modal and return file list."""
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    assets.reload()
    runs.reload()
    runner = ExperimentRunner(config, Path(ASSETS_MOUNT), Path(RUNS_MOUNT), run_id, runs.commit)
    runner.export()
    snapshot_dir = runner.root / "snapshot"
    manifest = read_json(snapshot_dir / "manifest.json")
    return ["manifest.json", *manifest["files"].keys()]


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def gpu_stage(run_id: str, stage: str, strategy: str = "") -> None:
    """Execute one A100-80GB GPU stage (``sweep``, ``pilot``, or ``evaluate``)."""
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    assets.reload()
    runs.reload()
    runner = ExperimentRunner(config, Path(ASSETS_MOUNT), Path(RUNS_MOUNT), run_id, runs.commit)
    if stage == "sweep":
        runner.sweep(device="cuda:0", strategy=strategy)
    elif stage in {"pilot", "evaluate"}:
        runner.evaluate(pilot=(stage == "pilot"), device="cuda:0")
    else:
        raise ValueError(f"Unsupported GPU stage: {stage}")


@app.local_entrypoint()
def main(run_id: str, stage: str = "all", strategy: str = "") -> None:
    """Run requested Modal stages and pull verified snapshots to ``data/saved_runs``."""
    valid = {"prepare", "pilot", "sweep", "evaluate", "export", "all"}
    if stage not in valid:
        raise ValueError(f"Invalid Modal stage {stage!r}; expected one of {sorted(valid)}.")
    if strategy and strategy not in STRATEGY_NAMES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from {list(STRATEGY_NAMES)}.")

    snapshots = CONFIG.path("snapshots")
    local_run = run_directory(snapshots / "strategies" / strategy if strategy else snapshots, run_id)
    remote_run_id = f"strategy-{strategy}-{run_id}" if strategy else run_id

    if stage in {"prepare", "all"}:
        print(f"Prepared checkpoint {prepare_remote.remote()}")
    if stage in {"sweep", "all"}:
        gpu_stage.remote(remote_run_id, "sweep", strategy)
    if stage in {"pilot"}:
        gpu_stage.remote(remote_run_id, "pilot")
    if stage in {"evaluate", "all"}:
        gpu_stage.remote(remote_run_id, "evaluate")
    if stage in {"export", "all"}:
        files = export_remote.remote(remote_run_id)
        local_snap = local_run / "snapshot"
        local_snap.mkdir(parents=True, exist_ok=True)
        for name in [*sorted(set(files) - {"manifest.json"}), "manifest.json"]:
            tmp = local_snap / f"{name}.part"
            with tmp.open("wb") as stream:
                for block in runs.read_file(f"{remote_run_id}/snapshot/{name}"):
                    stream.write(block)
            tmp.replace(local_snap / name)
        manifest = read_json(local_snap / "manifest.json")
        verify_inventory(local_snap, manifest["files"])
        print(f"Verified snapshot saved at {local_snap}")



@app.function(**resources, max_containers=1)
def tiles_remote(name: str) -> dict[str, bytes]:
    """Cut one tile set out of the prepared checkpoint on a CPU container."""
    import tempfile

    from src.blocks import extract_set

    assets.reload()
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    with tempfile.TemporaryDirectory() as work:
        extract_set(config, name, Path(ASSETS_MOUNT) / "model/model.safetensors", Path(work))
        return {path.name: path.read_bytes() for path in Path(work).iterdir()}


@app.local_entrypoint()
def tiles():
    """Write ``data/tiles`` and ``data/tiles_holdout`` (CPU only, one time)."""
    names = [name for name in ("tiles", "tiles_holdout") if not (CONFIG.path(name) / "parent.json").exists()]
    for name, files in zip(names, tiles_remote.map(names)):
        folder = CONFIG.path(name)
        folder.mkdir(parents=True, exist_ok=True)
        for filename, content in files.items():
            (folder / filename).write_bytes(content)
        print(folder, {filename: len(content) for filename, content in files.items()})


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def matrix_gpu(run_id: str, pilot: bool) -> dict:
    """Measure integer and floating-point storage variants against one FP32 reference."""
    import hashlib
    import importlib.metadata
    import tempfile
    import time

    import torch

    from src.io import sha256_file, write_json

    start = time.perf_counter()
    assets.reload()
    asset_dir = Path(ASSETS_MOUNT)
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    asset_manifest = read_json(asset_dir / "manifest.json")
    if (asset_manifest["model_repo"] != config["model"]["repo"]
            or asset_manifest["model_revision"] != config["model"]["revision"]
            or asset_manifest["dataset_repo"] != config["dataset"]["repo"]
            or asset_manifest["dataset_revision"] != config["dataset"]["revision"]):
        raise ValueError("Prepared assets differ from the configured model or dataset")
    if sha256_file(asset_dir / asset_manifest["dataset_parquet"]) != asset_manifest["dataset_sha256"]:
        raise ValueError("Dataset checksum mismatch")

    # FP16/BF16 storage modes and the repeated FP32 pass are config.yaml evaluation flags.
    source = hashlib.sha256()
    for path in sorted((config.root / "src").rglob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    with tempfile.TemporaryDirectory() as work:
        runner = ExperimentRunner(config, asset_dir, work, run_id)
        sweep_start = time.perf_counter()
        sweep = runner.sweep()
        evaluation_start = time.perf_counter()
        evaluation = runner.evaluate(pilot=pilot)
        evaluation_seconds = time.perf_counter() - evaluation_start
    payload = dict(run_id=run_id, pilot=pilot, config_fingerprint=config.fingerprint, config=config.data,
                source_sha256=source.hexdigest(), assets=asset_manifest, strategy_names=list(STRATEGY_NAMES),
                packages={name: importlib.metadata.version(name) for name in
                          ("torch", "transformers", "numpy", "safetensors")},
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                gpu_function_seconds=time.perf_counter()-start, sweep_seconds=evaluation_start-sweep_start,
                evaluation_seconds=evaluation_seconds, sweep=sweep, evaluation=evaluation)
    # Persist on the volume too, so a dropped client connection does not lose the run.
    write_json(Path(RUNS_MOUNT) / "matrix" / run_id / ("pilot.json" if pilot else "full.json"), payload)
    runs.commit()
    return payload


@app.local_entrypoint()
def matrix(run_id: str, stage: str = "pilot", fetch: bool = False):
    """Run a standalone pilot or full calibration and evaluate all storage modes (``--fetch``: download a finished run)."""
    import json

    from src.io import sha256_file, write_json

    if stage not in ("pilot", "full"):
        raise ValueError("stage must be pilot or full")
    folder = run_directory(CONFIG.path("snapshots") / "matrix", run_id) / stage
    path = folder / "matrix.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    if fetch:
        payload = json.loads(b"".join(runs.read_file(f"matrix/{run_id}/{stage}.json")))
    else:
        payload = matrix_gpu.remote(run_id, stage == "pilot")
    payload["launcher_sha256"] = sha256_file(Path(__file__))
    write_json(path, payload)
    write_json(folder / "manifest.json", {"files": {path.name: sha256_file(path)}})
    print(folder)


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def holdout_gpu(run_id: str, pilot: bool) -> dict:
    """E5 and E13 of report/du_doan_E4_E17.md (src.gpu_holdout): k across thresholds, logit L2 on every position."""
    import hashlib
    import importlib.metadata
    import time

    import torch

    from src.gpu_holdout import evaluate_holdout, jobs
    from src.io import sha256_file, write_json

    start = time.perf_counter()
    assets.reload()
    asset_dir = Path(ASSETS_MOUNT)
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    asset_manifest = read_json(asset_dir / "manifest.json")
    if (asset_manifest["model_revision"] != config["model"]["revision"]
            or asset_manifest["dataset_revision"] != config["dataset"]["revision"]):
        raise ValueError("Prepared assets differ from the configured revisions")
    if sha256_file(asset_dir / asset_manifest["dataset_parquet"]) != asset_manifest["dataset_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    source = hashlib.sha256()
    for path in sorted((config.root / "src").rglob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    evaluation = evaluate_holdout(config, asset_dir, pilot=pilot)
    payload = dict(run_id=run_id, pilot=pilot, config_fingerprint=config.fingerprint, config=config.data,
                   source_sha256=source.hexdigest(), assets=asset_manifest, jobs=[list(j) for j in jobs(config)],
                   packages={name: importlib.metadata.version(name) for name in
                             ("torch", "transformers", "numpy", "safetensors")},
                   gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                   gpu_function_seconds=time.perf_counter() - start, evaluation=evaluation)
    write_json(Path(RUNS_MOUNT) / "holdout_gpu" / run_id / ("pilot.json" if pilot else "full.json"), payload)
    runs.commit()
    return payload


@app.local_entrypoint()
def holdout(run_id: str, stage: str = "pilot", fetch: bool = False):
    """Run E5 + E13 and save the verified snapshot under data/saved_runs/holdout_gpu/<run_id>/<stage>/."""
    import json

    from src.io import sha256_file, write_json

    if stage not in ("pilot", "full"):
        raise ValueError("stage must be pilot or full")
    folder = run_directory(CONFIG.path("snapshots") / "holdout_gpu", run_id) / stage
    path = folder / "holdout.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    if fetch:
        payload = json.loads(b"".join(runs.read_file(f"holdout_gpu/{run_id}/{stage}.json")))
    else:
        payload = holdout_gpu.remote(run_id, stage == "pilot")
    payload["launcher_sha256"] = sha256_file(Path(__file__))
    write_json(path, payload)
    write_json(folder / "manifest.json", {"files": {path.name: sha256_file(path)}})
    print(folder)


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def decompose_gpu(run_id: str, pilot: bool) -> dict:
    """Score the variants of config.yaml decompose_run (src.decompose.run_specs) against FP32."""
    import hashlib
    import importlib.metadata
    import time

    import torch

    from src.decompose import evaluate_sources, run_specs
    from src.io import sha256_file

    start = time.perf_counter()
    assets.reload()
    asset_dir = Path(ASSETS_MOUNT)
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    asset_manifest = read_json(asset_dir / "manifest.json")
    if (asset_manifest["model_revision"] != config["model"]["revision"]
            or asset_manifest["dataset_revision"] != config["dataset"]["revision"]):
        raise ValueError("Prepared assets differ from the configured revisions")
    if sha256_file(asset_dir / asset_manifest["dataset_parquet"]) != asset_manifest["dataset_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    source = hashlib.sha256()
    for path in sorted((config.root / "src").rglob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    evaluation = evaluate_sources(config, asset_dir, pilot=pilot)
    payload = dict(run_id=run_id, pilot=pilot, config_fingerprint=config.fingerprint, config=config.data,
                source_sha256=source.hexdigest(), assets=asset_manifest,
                specs=[{**spec, "bits": list(spec["bits"]), "kinds": list(spec["kinds"])} for spec in run_specs(config)],
                packages={name: importlib.metadata.version(name) for name in
                          ("torch", "transformers", "numpy", "safetensors")},
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                gpu_function_seconds=time.perf_counter() - start, evaluation=evaluation)
    # Persist on the volume too, so a dropped client connection does not lose the run.
    from src.io import write_json

    write_json(Path(RUNS_MOUNT) / "decompose" / run_id / ("pilot.json" if pilot else "full.json"), payload)
    runs.commit()
    return payload


@app.local_entrypoint()
def decompose(run_id: str, stage: str = "pilot", fetch: bool = False):
    """Measure the model-level harm of clipping alone and rounding alone.

    ``--fetch`` skips the GPU and downloads a finished run from the runs volume
    (use after ``modal run --detach`` if the local client lost its connection).
    """
    import json

    from src.io import sha256_file, write_json

    if stage not in ("pilot", "full"):
        raise ValueError("stage must be pilot or full")
    folder = run_directory(CONFIG.path("snapshots") / "decompose", run_id) / stage
    path = folder / "decompose.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    if fetch:
        payload = json.loads(b"".join(runs.read_file(f"decompose/{run_id}/{stage}.json")))
    else:
        payload = decompose_gpu.remote(run_id, stage == "pilot")
    payload["launcher_sha256"] = sha256_file(Path(__file__))
    write_json(path, payload)
    write_json(folder / "manifest.json", {"files": {path.name: sha256_file(path)}})
    print(folder)


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=5)
def mechanism_gpu(run_id: str, part: str, pilot: bool) -> dict:
    """One part of report/giao_thuc_P999.md: a job group of src.threshold_mechanism, or ``layers``."""
    import hashlib
    import importlib.metadata
    import time

    import torch

    from src.io import sha256_file, write_json
    from src.threshold_mechanism import evaluate_jobs, layer_errors

    start = time.perf_counter()
    assets.reload()
    asset_dir = Path(ASSETS_MOUNT)
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    asset_manifest = read_json(asset_dir / "manifest.json")
    if (asset_manifest["model_revision"] != config["model"]["revision"]
            or asset_manifest["dataset_revision"] != config["dataset"]["revision"]):
        raise ValueError("Prepared assets differ from the configured revisions")
    if sha256_file(asset_dir / asset_manifest["dataset_parquet"]) != asset_manifest["dataset_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    source = hashlib.sha256()
    for path in sorted((config.root / "src").rglob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    result = (layer_errors(config, asset_dir, pilot) if part == "layers"
              else evaluate_jobs(config, asset_dir, part, pilot))
    payload = dict(run_id=run_id, part=part, pilot=pilot, config_fingerprint=config.fingerprint, config=config.data,
                   source_sha256=source.hexdigest(), assets=asset_manifest,
                   packages={name: importlib.metadata.version(name) for name in
                             ("torch", "transformers", "numpy", "safetensors")},
                   gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                   gpu_function_seconds=time.perf_counter() - start, result=result)
    write_json(Path(RUNS_MOUNT) / "mechanism" / run_id / ("pilot" if pilot else "full") / f"{part}.json", payload)
    runs.commit()
    return payload


@app.local_entrypoint()
def mechanism(run_id: str, stage: str = "pilot", fetch: bool = False, study: str = "main"):
    """Run the parts of one P99.9 study (``main``, the ``local`` follow-up, or only ``layers``) in parallel; save one verified snapshot."""
    import json
    import subprocess

    from src.io import sha256_file, write_json
    from src.threshold_mechanism import job_groups, local_groups

    if stage not in ("pilot", "full"):
        raise ValueError("stage must be pilot or full")
    folder = run_directory(CONFIG.path("snapshots") / "mechanism", run_id) / stage
    if folder.exists():
        raise FileExistsError(f"{folder} already exists")
    if study not in ("main", "local", "layers"):
        raise ValueError("study must be main, local or layers")
    parts = {"main": [*job_groups(CONFIG), "layers"], "local": list(local_groups(CONFIG)), "layers": ["layers"]}[study]
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if fetch:
        payloads = [json.loads(b"".join(runs.read_file(f"mechanism/{run_id}/{stage}/{part}.json"))) for part in parts]
    else:
        payloads = list(mechanism_gpu.starmap([(run_id, part, stage == "pilot") for part in parts]))
    for part, payload in zip(parts, payloads, strict=True):
        payload.update(launcher_sha256=sha256_file(Path(__file__)), checkout_commit=commit or None)
        write_json(folder / f"{part}.json", payload)
    write_json(folder / "manifest.json", {"files": {f"{p}.json": sha256_file(folder / f"{p}.json") for p in parts}})
    print(folder)


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def strategy_gpu(
    pilot: bool,
    run_id: str,
    bits_csv: str = "4,8",
    strategy_name: str = Group128Asym.name,
) -> dict:
    """Evaluate a single strategy (e.g. Group128Asym) on A100-80GB."""
    import hashlib
    import importlib.metadata
    import tempfile
    import time

    import torch

    from src.config import compute_fingerprint
    from src.io import sha256_file

    start = time.perf_counter()
    assets.reload()
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    base_fingerprint = config.fingerprint
    bits_list = [int(b.strip()) for b in bits_csv.split(",") if b.strip()]
    config.data["quantization"].update({"bits": bits_list})
    config = Config(config.root, config.data, compute_fingerprint(config.data))
    asset_manifest = read_json(Path(ASSETS_MOUNT) / "manifest.json")
    if (
        asset_manifest["model_revision"] != config["model"]["revision"]
        or asset_manifest["dataset_revision"] != config["dataset"]["revision"]
    ):
        raise ValueError("Prepared assets differ from the configured revisions")
    source = hashlib.sha256()
    for path in sorted((config.root / "src").rglob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    with tempfile.TemporaryDirectory() as work:
        runner = ExperimentRunner(config, Path(ASSETS_MOUNT), work, run_id)
        sweep = runner.sweep(strategy=strategy_name)
        evaluation = runner.evaluate(pilot=pilot)
    return dict(
        run_id=run_id,
        pilot=pilot,
        bits=bits_list,
        base_fingerprint=base_fingerprint,
        fingerprint=config.fingerprint,
        source_sha256=source.hexdigest(),
        assets=asset_manifest,
        packages={
            p: importlib.metadata.version(p)
            for p in ("torch", "transformers", "numpy", "safetensors")
        },
        gpu=torch.cuda.get_device_name(),
        cuda=torch.version.cuda,
        elapsed_gpu_function_s=time.perf_counter() - start,
        sweep=sweep,
        evaluation=evaluation,
    )


@app.local_entrypoint()
def group_asym(run_id: str, stage: str = "pilot", bits: str = "4"):
    """Run Group128Asym (G=128 asymmetric [0, 15] with integer zero-point) on Modal A100."""
    import subprocess
    from src.io import sha256_file, write_json

    if stage not in ("pilot", "full"):
        raise ValueError("stage must be pilot or full")
    directory = run_directory(CONFIG.path("snapshots") / "group_asym", run_id)
    directory.mkdir(parents=True, exist_ok=True)
    out_path = directory / f"{stage}-asym.json"
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists. Use a fresh run ID.")
    payload = strategy_gpu.remote(stage == "pilot", run_id, bits, Group128Asym.name)
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    payload["checkout_commit"] = commit.stdout.strip() or None
    payload["launcher_sha256"] = sha256_file(Path(__file__))
    write_json(out_path, payload)
    names = sorted(p.name for p in directory.glob(f"{stage}-*.json"))
    write_json(
        directory / f"{stage}-manifest.json",
        {"files": {name: sha256_file(directory / name) for name in names}},
    )
    print(directory)
