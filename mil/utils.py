from __future__ import annotations

import fcntl
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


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
