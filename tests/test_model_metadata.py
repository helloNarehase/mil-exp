from __future__ import annotations

import types

import torch
from torch import nn

from mil.encoder_adapters import EncodedFeatures, EncoderAdapter
from mil.heads import ABMIL
from mil.train_finetune import model_metadata
from mil.train_upperbound import online_model_metadata
from mil.trainer import ExperimentModel


class MetadataEncoder(EncoderAdapter):
    tuning = "lora"

    def __init__(self) -> None:
        super().__init__()
        self.spec = types.SimpleNamespace(source="test", model_id="test")
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, batch, feature_kind) -> EncodedFeatures:
        raise NotImplementedError

    def metadata(self) -> dict[str, int]:
        return {"lora_rank": 4, "lora_linear_layers": 3}


def make_model() -> ExperimentModel:
    return ExperimentModel(MetadataEncoder(), ABMIL(input_dim=4, hidden_dim=4))


def test_finetune_model_metadata_reads_the_models_encoder() -> None:
    metadata = model_metadata(make_model(), "lora4")

    assert metadata["lora_rank"] == 4
    assert metadata["lora_linear_layers"] == 3


def test_upperbound_model_metadata_reads_the_models_encoder() -> None:
    metadata = online_model_metadata(make_model())

    assert metadata["lora_rank"] == 4
    assert metadata["lora_linear_layers"] == 3
