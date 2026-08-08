from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn


ADAPTER_CHECKPOINT_VERSION = 1


def adapter_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return only task-specific/trainable weights, never the frozen base model."""
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def load_adapter_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    named = dict(model.named_parameters())
    resolved: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    for saved_name, value in state.items():
        target = next((candidate for candidate in _parameter_aliases(saved_name) if candidate in named), None)
        if target is None:
            missing.append(saved_name)
        else:
            resolved[target] = value
    if missing:
        raise KeyError(f"Adapter checkpoint contains unknown parameters: {sorted(missing)[:5]}")
    for name, value in resolved.items():
        named[name].data.copy_(value.to(device=named[name].device, dtype=named[name].dtype))


def _parameter_aliases(name: str) -> tuple[str, ...]:
    aliases = [name]
    if name.startswith("head."):
        aliases.append(name.removeprefix("head."))
    else:
        aliases.append(f"head.{name}")
    if name.startswith("encoder.backbone."):
        aliases.append(name.replace("encoder.backbone.", "encoder.", 1))
    elif name.startswith("encoder."):
        aliases.append(name.replace("encoder.", "encoder.backbone.", 1))
    if name.startswith("auxiliary_projector.projection."):
        aliases.append(name.replace("auxiliary_projector.projection.", "auxiliary_projector.", 1))
    elif name.startswith("auxiliary_projector."):
        aliases.append(name.replace("auxiliary_projector.", "auxiliary_projector.projection.", 1))
    return tuple(dict.fromkeys(aliases))


def save_epoch_adapter(
    run_dir: Path,
    epoch: int,
    model: nn.Module,
    metadata: dict[str, Any],
    metrics: dict[str, float],
) -> Path:
    checkpoint_dir = run_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"epoch_{epoch:03d}.adapter.pt"
    payload = {
        "schema_version": ADAPTER_CHECKPOINT_VERSION,
        "epoch": int(epoch),
        **metadata,
        "metrics": metrics,
        "state_dict": adapter_state_dict(model),
    }
    temporary = checkpoint_path.with_name(f".{checkpoint_path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, checkpoint_path)
    finally:
        temporary.unlink(missing_ok=True)
    return checkpoint_path


def write_checkpoint_index(
    run_dir: Path,
    checkpoints: list[dict[str, Any]],
    best_epoch: int,
    selection_metric: str,
) -> None:
    path = run_dir / "checkpoint_index.json"
    payload = {
        "schema_version": ADAPTER_CHECKPOINT_VERSION,
        "selection_metric": selection_metric,
        "best_epoch": int(best_epoch),
        "checkpoints": checkpoints,
    }
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def best_adapter_checkpoint(run_dir: Path) -> Path:
    index_path = run_dir / "checkpoint_index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    best_epoch = int(payload["best_epoch"])
    return run_dir / "checkpoints" / f"epoch_{best_epoch:03d}.adapter.pt"


def load_adapter_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    return payload
