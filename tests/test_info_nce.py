from __future__ import annotations

import pytest
import torch
from torch import nn

from mil.projectors import Projector
from mil.train import ContrastiveProjectionHead, info_nce_loss, sample_projected_tokens


def test_info_nce_uses_fixed_negative_token_budget_and_backpropagates() -> None:
    features = torch.randn(8, 196, 16, requires_grad=True)
    attention = torch.softmax(torch.randn(8, 196), dim=1)
    labels = torch.tensor([0, 1, 1, 1, 1, 1, 1, 1])
    projector = ContrastiveProjectionHead(16, 8)

    loss = info_nce_loss(
        features,
        attention,
        labels,
        0.07,
        0.1,
        projector=projector,
        negative_tokens=128,
    )
    loss.backward()

    assert torch.isfinite(loss)
    assert features.grad is not None
    assert all(parameter.grad is not None for parameter in projector.parameters())


def test_info_nce_rejects_insufficient_negative_tokens() -> None:
    features = torch.randn(2, 64, 8)
    attention = torch.softmax(torch.randn(2, 64), dim=1)
    labels = torch.tensor([0, 1])

    with pytest.raises(ValueError, match="requested 128 negative tokens"):
        info_nce_loss(
            features,
            attention,
            labels,
            0.07,
            0.1,
            projector=nn.Identity(),
            negative_tokens=128,
        )


def test_info_nce_prefers_the_paired_positive_over_negative_keys() -> None:
    features = torch.zeros(2, 128, 2)
    features[0, :, 1] = 1.0
    features[1, :2, 0] = 1.0
    attention = torch.zeros(2, 128)
    attention[1, :2] = 1.0
    labels = torch.tensor([0, 1])

    loss = info_nce_loss(
        features,
        attention,
        labels,
        temperature=0.07,
        top_k_percent=0.01,
        projector=nn.Identity(),
        negative_tokens=128,
    )

    assert loss.item() < 1e-3


def test_shared_projector_produces_signed_fixed_budget_sigreg_features() -> None:
    features = torch.rand(3, 196, 16, requires_grad=True)
    projector = ContrastiveProjectionHead(16, 8)

    projected = sample_projected_tokens(features, projector, tokens_per_bag=32)
    projected.square().mean().backward()

    assert projected.shape == (3 * 32, 8)
    assert (projected < 0).any()
    assert features.grad is not None


def test_direct_projector_is_identity_and_has_no_trainable_parameters() -> None:
    features = torch.randn(2, 16, 512, requires_grad=True)
    projector = Projector("nce", projection_type="identity")

    projected = projector(features)
    projected.square().mean().backward()

    torch.testing.assert_close(projected, features)
    assert sum(parameter.numel() for parameter in projector.parameters()) == 0
    assert features.grad is not None


def test_direct_sigreg_token_path_preserves_every_token() -> None:
    features = torch.randn(3, 196, 512)

    direct = sample_projected_tokens(features, nn.Identity(), tokens_per_bag=None)

    assert direct.shape == (3 * 196, 512)
    torch.testing.assert_close(direct, features.flatten(0, 1))
