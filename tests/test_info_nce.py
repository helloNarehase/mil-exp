from __future__ import annotations

import pytest
import torch

from mil.train import info_nce_loss


def test_info_nce_uses_fixed_negative_token_budget_and_backpropagates() -> None:
    features = torch.randn(8, 196, 16, requires_grad=True)
    attention = torch.softmax(torch.randn(8, 196), dim=1)
    labels = torch.tensor([0, 1, 1, 1, 1, 1, 1, 1])

    loss = info_nce_loss(features, attention, labels, 0.07, 0.1, negative_tokens=128)
    loss.backward()

    assert torch.isfinite(loss)
    assert features.grad is not None


def test_info_nce_rejects_insufficient_negative_tokens() -> None:
    features = torch.randn(2, 64, 8)
    attention = torch.softmax(torch.randn(2, 64), dim=1)
    labels = torch.tensor([0, 1])

    with pytest.raises(ValueError, match="requested 128 negative tokens"):
        info_nce_loss(features, attention, labels, 0.07, 0.1, negative_tokens=128)
