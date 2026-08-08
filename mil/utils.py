from __future__ import annotations

import fcntl
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


REPRODUCIBILITY_VERSION = "strict_seeded_factories_pinned_assets_spatial_split_v2"
OFFICIAL_ASSET_PINS = {
    "eupe_repository_commit": "f6cdf04d82b97009941a27e9bed3ca17ac7e0366",
    "eupe_weights_sha256": "fcdb6b9e1c467962bb0a50b983d0fb4cec56674f32fc51d3359001677abc6922",
    "tipsv2_repository_commit": "71674ec65f8e97a067966c6d3fb9665f2df2d98e",
    "tipsv2_weights_sha256": "3cb3d9ce3509898e16bfed69ab2cbd5f303c35c9bc242a2a90c8799b393b23e6",
}


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    strict = os.environ.get("MIL_STRICT_REPRODUCIBILITY") == "1"
    if strict and os.environ.get("PYTHONHASHSEED") != str(seed):
        raise RuntimeError(
            f"PYTHONHASHSEED must be {seed} before interpreter startup; "
            "launch experiments through run_experiment_python."
        )
    if strict and torch.cuda.is_available() and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
        raise RuntimeError("Strict CUDA reproducibility requires CUBLAS_WORKSPACE_CONFIG before startup.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=False)


def reproducibility_metadata(seed: int, device: torch.device) -> dict[str, object]:
    device_name = None
    if device.type == "cuda" and torch.cuda.is_available():
        device_name = torch.cuda.get_device_name(device)
        device_capability = list(torch.cuda.get_device_capability(device))
    else:
        device_capability = None
    return {
        "reproducibility_version": REPRODUCIBILITY_VERSION,
        "strict_determinism": torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cpu_threads": os.environ.get("OMP_NUM_THREADS"),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "tf32_cuda_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": torch.backends.cudnn.version(),
        "device_type": device.type,
        "device_name": device_name,
        "device_capability": device_capability,
        "assigned_gpu": os.environ.get("MIL_ASSIGNED_GPU"),
        "seed": seed,
        "official_asset_pins": OFFICIAL_ASSET_PINS,
    }


def auto_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def merge_json_results(path: Path, results: list[dict[str, object]]) -> None:
    """Atomically merge run summaries written by concurrent GPU workers."""
    if not results:
        return
    ensure_dir(path.parent)
    lock_path = path.with_suffix(f"{path.suffix}.lock")
    identity_fields = ("encoder", "model", "tuning", "objective", "seed")

    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        existing: list[dict[str, object]] = []
        if path.exists():
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(loaded, list):
                raise TypeError(f"Expected a JSON list in {path}.")
            existing = loaded

        merged = {
            tuple(str(row.get(field, "")) for field in identity_fields): row
            for row in existing
        }
        for row in results:
            key = tuple(str(row.get(field, "")) for field in identity_fields)
            merged[key] = row

        ordered = [merged[key] for key in sorted(merged)]
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            temporary.write_text(
                json.dumps(ordered, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
