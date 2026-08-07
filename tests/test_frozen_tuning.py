from __future__ import annotations

import unittest

import torch
from torch import nn

from mil.train_finetune import ImageMILModel


class DummyHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(4, 2)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        pooled = features.mean(dim=1)
        return {
            "logits": self.classifier(pooled),
            "attention": torch.ones(features.shape[:2], device=features.device) / features.shape[1],
            "feat": features,
        }


class FrozenTuningTest(unittest.TestCase):
    def test_train_keeps_frozen_encoder_in_eval_mode(self) -> None:
        encoder = nn.Sequential(nn.Linear(4, 4), nn.Dropout(p=0.5))
        encoder.requires_grad_(False)
        model = ImageMILModel(encoder, DummyHead(), freeze_encoder=True)

        model.train()

        self.assertTrue(model.training)
        self.assertTrue(model.head.training)
        self.assertFalse(model.encoder.training)

    def test_backward_updates_only_head_graph(self) -> None:
        encoder = nn.Sequential(nn.Linear(4, 4), nn.ReLU())
        encoder.requires_grad_(False)
        model = ImageMILModel(encoder, DummyHead(), freeze_encoder=True)

        loss = model(torch.randn(3, 5, 4))["logits"].sum()
        loss.backward()

        self.assertTrue(all(parameter.grad is None for parameter in model.encoder.parameters()))
        self.assertTrue(all(parameter.grad is not None for parameter in model.head.parameters()))


if __name__ == "__main__":
    unittest.main()
