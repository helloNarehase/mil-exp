from __future__ import annotations

import json

import torch
from torch import nn

from mil.checkpoints import (
    adapter_state_dict,
    best_adapter_checkpoint,
    load_adapter_checkpoint,
    load_adapter_state_dict,
    save_epoch_adapter,
    write_checkpoint_index,
)


def test_adapter_checkpoint_saves_only_trainable_parameters_for_every_epoch(tmp_path) -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    model[0].requires_grad_(False)
    rows = []
    for epoch in (1, 2):
        path = save_epoch_adapter(tmp_path, epoch, model, {"regime": "lora4"}, {"val_loss": 1.0 / epoch})
        rows.append({"epoch": epoch, "path": str(path.relative_to(tmp_path))})
    write_checkpoint_index(tmp_path, rows, best_epoch=2, selection_metric="val_loss_min")

    state = load_adapter_checkpoint(best_adapter_checkpoint(tmp_path))

    assert set(state) == {"1.weight", "1.bias"}
    assert set(adapter_state_dict(model)) == set(state)
    assert json.loads((tmp_path / "checkpoint_index.json").read_text())["best_epoch"] == 2


def test_adapter_loader_accepts_composed_and_legacy_parameter_prefixes() -> None:
    bare_head = nn.Linear(4, 2)
    expected = {
        "head.weight": torch.randn_like(bare_head.weight),
        "head.bias": torch.randn_like(bare_head.bias),
    }

    load_adapter_state_dict(bare_head, expected)

    torch.testing.assert_close(bare_head.weight, expected["head.weight"])
    torch.testing.assert_close(bare_head.bias, expected["head.bias"])
