from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn


ProjectorKind = Literal["nce", "lejepa"]
ProjectionType = Literal["mlp", "identity"]
INFO_NCE_VERSION = "attention_selected_intra_bag_pairs_v2_shared_projector"
INFO_NCE_DIRECT_VERSION = "attention_selected_intra_bag_pairs_v2_direct_512d"
SIGREG_VERSION = "fixed_token_budget_projected_v1"
SIGREG_DIRECT_VERSION = "all_tokens_direct_512d_v1"


def is_direct_objective(objective: str) -> bool:
    return objective in {"nce_direct", "lejepa_direct"}


def info_nce_version_for(objective: str) -> str | None:
    if not objective.startswith("nce"):
        return None
    return INFO_NCE_DIRECT_VERSION if objective == "nce_direct" else INFO_NCE_VERSION


def sigreg_version_for(objective: str) -> str | None:
    if not objective.startswith("lejepa"):
        return None
    return SIGREG_DIRECT_VERSION if objective == "lejepa_direct" else SIGREG_VERSION


class ProjectionMLP(nn.Module):
    def __init__(self, input_dim: int = 512, output_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float())


class Projector(nn.Module):
    """Optional projection and objective-specific regularization policy."""

    def __init__(
        self,
        kind: ProjectorKind,
        input_dim: int = 512,
        output_dim: int = 128,
        projection_type: ProjectionType = "mlp",
        weight: float = 0.1,
        temperature: float = 0.07,
        top_k_percent: float = 0.1,
        negative_tokens: int = 128,
        tokens_per_bag: int | None = 128,
        lejepa_num_slices: int = 128,
        lejepa_t_max: float = 3.0,
        lejepa_n_points: int = 17,
    ) -> None:
        super().__init__()
        if kind not in {"nce", "lejepa"}:
            raise ValueError(f"Unknown projector kind: {kind}")
        if projection_type not in {"mlp", "identity"}:
            raise ValueError(f"Unknown projection type: {projection_type}")
        self.kind = kind
        self.projection_type = projection_type
        self.weight = weight
        self.temperature = temperature
        self.top_k_percent = top_k_percent
        self.negative_tokens = negative_tokens
        self.tokens_per_bag = tokens_per_bag
        self.projection = (
            ProjectionMLP(input_dim, output_dim)
            if projection_type == "mlp"
            else nn.Identity()
        )
        self.regularizer = None
        if kind == "lejepa" and weight > 0:
            self.regularizer = build_lejepa_loss(
                num_slices=lejepa_num_slices,
                t_max=lejepa_t_max,
                n_points=lejepa_n_points,
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.projection(features)

    def regularization_loss(
        self,
        features: torch.Tensor,
        attention: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if self.weight <= 0:
            zero = features.new_zeros(())
            return zero, {"nce_loss": 0.0, "sigreg_loss": 0.0, "nce_active_fraction": 0.0}
        if self.kind == "nce":
            loss = info_nce_loss(
                features,
                attention,
                labels,
                temperature=self.temperature,
                top_k_percent=self.top_k_percent,
                projector=self,
                negative_tokens=self.negative_tokens,
            )
            active = float(bool((labels == 0).any() and (labels == 1).any()))
            return self.weight * loss, {
                "nce_loss": float(loss.detach().cpu()),
                "sigreg_loss": 0.0,
                "nce_active_fraction": active,
            }
        if self.regularizer is None:
            raise RuntimeError("LeJEPA projector has no SIGReg regularizer.")
        embeddings = sample_projected_tokens(features, self, self.tokens_per_bag)
        loss = self.regularizer(embeddings)
        return self.weight * loss, {
            "nce_loss": 0.0,
            "sigreg_loss": float(loss.detach().cpu()),
            "nce_active_fraction": 0.0,
        }


def info_nce_loss(
    features: torch.Tensor,
    attention: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    top_k_percent: float,
    projector: nn.Module,
    negative_tokens: int = 128,
) -> torch.Tensor:
    positive_bags = labels == 1
    negative_bags = labels == 0
    if not positive_bags.any() or not negative_bags.any():
        return features.new_zeros(())
    num_tokens = features.shape[1]
    top_k = min(max(2, int(num_tokens * top_k_percent)), num_tokens)
    if top_k < 2:
        raise ValueError("InfoNCE requires at least two selected positive tokens per bag.")
    projected = F.normalize(projector(features), p=2, dim=-1)
    anchors: list[torch.Tensor] = []
    positive_keys: list[torch.Tensor] = []
    for bag_features, bag_attention in zip(projected[positive_bags], attention[positive_bags], strict=True):
        selected = bag_features[torch.topk(bag_attention.detach(), k=top_k).indices]
        anchors.append(selected)
        positive_keys.append(torch.roll(selected, shifts=1, dims=0))
    queries = torch.cat(anchors)
    positives = torch.cat(positive_keys)
    negatives = projected[negative_bags].flatten(0, 1)
    if negatives.shape[0] < negative_tokens:
        raise ValueError(
            f"NCE requested {negative_tokens} negative tokens, but the batch only has {negatives.shape[0]}."
        )
    negatives = negatives[torch.randperm(negatives.shape[0], device=negatives.device)[:negative_tokens]]
    logits = torch.cat(
        [(queries * positives).sum(dim=1, keepdim=True), queries @ negatives.T],
        dim=1,
    ) / temperature
    return F.cross_entropy(logits, torch.zeros(len(queries), dtype=torch.long, device=features.device))


def sample_projected_tokens(
    features: torch.Tensor,
    projector: nn.Module,
    tokens_per_bag: int | None,
) -> torch.Tensor:
    projected = projector(features.float())
    if tokens_per_bag is None:
        return projected.flatten(0, 1)
    budget = min(tokens_per_bag, projected.shape[1])
    if budget < projected.shape[1]:
        indices = torch.randperm(projected.shape[1], device=projected.device)[:budget]
        projected = projected[:, indices]
    return projected.flatten(0, 1)


def build_lejepa_loss(num_slices: int, t_max: float, n_points: int) -> nn.Module:
    try:
        import lejepa
    except ModuleNotFoundError as exc:
        missing = exc.name or "dependency"
        raise RuntimeError(
            f"LeJEPA requires importing lejepa, but '{missing}' is missing. Run `uv sync`."
        ) from exc
    try:
        univariate = lejepa.univariate.EppsPulley(t_max=t_max, num_points=n_points)
    except TypeError:
        univariate = lejepa.univariate.EppsPulley(t_max=t_max, n_points=n_points)
    return lejepa.multivariate.SlicingUnivariateTest(
        univariate_test=univariate,
        num_slices=num_slices,
    )
