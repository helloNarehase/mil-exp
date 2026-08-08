from __future__ import annotations

import json
import types

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

import mil.encoder_adapters as encoder_module
from mil.encoder_adapters import FrozenEncoder, LoRAEncoder
from mil.heads import ABMIL, PatchSeg
from mil.projectors import Projector
from mil.tasks import SegmentationTask
from mil.trainer import OptimizerConfig, Trainer


def test_composed_trainer_saves_every_epoch_as_adapter_only(tmp_path) -> None:
    samples = [
        {
            "features": torch.randn(4, 6),
            "mask": torch.tensor([[index % 2, 0], [0, 1]], dtype=torch.bool),
            "pixel_mask": torch.tensor([[index % 2, 0], [0, 1]], dtype=torch.bool),
            "label": torch.tensor(index % 2),
        }
        for index in range(6)
    ]
    loader = DataLoader(samples, batch_size=2)
    trainer = Trainer(
        FrozenEncoder.cached,
        lambda: PatchSeg(input_dim=6, grid_size=(2, 2), hidden_dim=8),
        projector=None,
        seed=42,
        device=torch.device("cpu"),
        task=SegmentationTask("mask", [0.5]),
        optimizer=OptimizerConfig(scheduler="none"),
    )

    result = trainer.fit(
        loader,
        loader,
        loader,
        epochs=2,
        run_dir=tmp_path,
        checkpoint_metadata={"regime": "test"},
    )

    checkpoints = sorted((tmp_path / "checkpoints").glob("*.adapter.pt"))
    assert len(checkpoints) == 2
    payload = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
    assert payload["state_dict"]
    assert all(name.startswith("head.") for name in payload["state_dict"])
    index = json.loads((tmp_path / "checkpoint_index.json").read_text())
    assert index["best_epoch"] == result.best_epoch


def test_lora_encoder_owns_only_lora_trainable_backbone_parameters(monkeypatch) -> None:
    class DummyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 4))

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.model(images)

    spec = types.SimpleNamespace(feature_dim=4)
    monkeypatch.setattr(encoder_module, "build_encoder", lambda name, frozen=True: (DummyBackbone(), spec))

    encoder = LoRAEncoder("fake", rank=2)
    names = [name for name, parameter in encoder.named_parameters() if parameter.requires_grad]

    assert names
    assert all("lora_" in name for name in names)
    assert encoder.metadata()["lora_rank"] == 2


def test_segmentation_head_rejects_auxiliary_projector() -> None:
    with pytest.raises(ValueError, match="only valid for ABMIL/TransMIL"):
        Trainer(
            FrozenEncoder.cached,
            lambda: PatchSeg(input_dim=6, grid_size=(2, 2)),
            lambda: Projector("nce"),
            device=torch.device("cpu"),
        )


def test_component_factories_make_seed_control_initialization() -> None:
    def initialized_weight(prior_draws: int) -> torch.Tensor:
        torch.manual_seed(999)
        torch.rand(prior_draws)
        trainer = Trainer(
            FrozenEncoder.cached,
            lambda: ABMIL(input_dim=8),
            seed=42,
            grid_size=(2, 2),
            device=torch.device("cpu"),
        )
        return trainer.model.head.feature_proj[0].weight.detach().clone()

    torch.testing.assert_close(initialized_weight(1), initialized_weight(100), rtol=0, atol=0)


def test_trainer_rejects_preinitialized_components() -> None:
    with pytest.raises(TypeError, match="zero-argument factory"):
        Trainer(
            FrozenEncoder.cached(),  # type: ignore[arg-type]
            lambda: ABMIL(input_dim=8),
            seed=42,
            grid_size=(2, 2),
            device=torch.device("cpu"),
        )
