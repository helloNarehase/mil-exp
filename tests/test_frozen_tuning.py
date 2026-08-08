from __future__ import annotations

import unittest

import torch
from torch import nn

from mil.encoder_adapters import FrozenEncoder
from mil.heads import ABMIL
from mil.trainer import ExperimentModel


class FrozenTuningTest(unittest.TestCase):
    def test_train_keeps_frozen_encoder_in_eval_mode(self) -> None:
        encoder = nn.Sequential(nn.Linear(4, 4), nn.Dropout(p=0.5))
        encoder.requires_grad_(False)
        model = ExperimentModel(FrozenEncoder(encoder), ABMIL(input_dim=4, hidden_dim=4))

        model.train()

        self.assertTrue(model.training)
        self.assertTrue(model.head.training)
        self.assertFalse(model.encoder.training)

    def test_backward_updates_only_head_graph(self) -> None:
        encoder = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
        encoder.requires_grad_(False)
        model = ExperimentModel(FrozenEncoder(encoder), ABMIL(input_dim=4, hidden_dim=4))

        loss = model({"image": torch.randn(3, 5, 4)})["logits"].sum()
        loss.backward()

        self.assertTrue(all(parameter.grad is None for parameter in model.encoder.parameters()))
        self.assertTrue(all(parameter.grad is not None for parameter in model.head.parameters()))


if __name__ == "__main__":
    unittest.main()
