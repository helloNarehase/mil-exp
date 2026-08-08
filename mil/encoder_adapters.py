from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn

from .encoders import EncoderSpec, build_encoder
from .lora import inject_lora, mark_lora_trainable, trainable_parameter_count


FeatureKind = Literal["tokens", "intermediates"]


@dataclass
class EncodedFeatures:
    """Canonical encoder output shared by cached, frozen, and LoRA paths."""

    tokens: torch.Tensor | None = None
    intermediates: torch.Tensor | None = None
    class_tokens: torch.Tensor | None = None

    def require_tokens(self) -> torch.Tensor:
        if self.tokens is None:
            raise RuntimeError("This head requires final patch tokens, but the encoder did not provide them.")
        return self.tokens

    def require_intermediates(self) -> torch.Tensor:
        if self.intermediates is None:
            raise RuntimeError("This head requires four intermediate maps, but the encoder did not provide them.")
        return self.intermediates


class EncoderAdapter(nn.Module):
    """Converts a loader batch into :class:`EncodedFeatures`."""

    tuning: str
    spec: EncoderSpec | None

    def forward(self, batch: dict[str, Any], feature_kind: FeatureKind) -> EncodedFeatures:
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        trainable, total = trainable_parameter_count(self)
        return {
            "encoder_trainable_params": trainable,
            "encoder_total_params": total,
            "lora_rank": None,
            "lora_linear_layers": 0,
        }


class FrozenEncoder(EncoderAdapter):
    """Frozen encoder strategy.

    With no backbone it consumes cached ``features`` directly. ``from_name``
    builds an online frozen backbone while keeping it in eval mode.
    """

    tuning = "frozen"

    def __init__(self, backbone: nn.Module | None = None, spec: EncoderSpec | None = None) -> None:
        super().__init__()
        self.backbone = backbone
        self.spec = spec
        if self.backbone is not None:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    @classmethod
    def cached(cls) -> FrozenEncoder:
        return cls()

    @classmethod
    def from_name(cls, name: str) -> FrozenEncoder:
        backbone, spec = build_encoder(name, frozen=True)
        return cls(backbone, spec)

    def train(self, mode: bool = True) -> FrozenEncoder:
        super().train(mode)
        self.training = False
        if self.backbone is not None:
            self.backbone.eval()
        return self

    def forward(self, batch: dict[str, Any], feature_kind: FeatureKind) -> EncodedFeatures:
        if "features" in batch:
            features = batch["features"]
            if feature_kind == "intermediates":
                return EncodedFeatures(intermediates=features, class_tokens=batch.get("class_tokens"))
            return EncodedFeatures(tokens=features)
        if self.backbone is None:
            raise RuntimeError("Cached FrozenEncoder expected a 'features' tensor in the batch.")
        images = batch["image"]
        with torch.no_grad():
            return _encode_images(self.backbone, images, feature_kind)


class LoRAEncoder(EncoderAdapter):
    tuning = "lora"

    def __init__(self, name: str, rank: int, alpha: float | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.backbone, self.spec = build_encoder(name, frozen=True)
        self.rank = rank
        self.replaced_layers = inject_lora(
            self.backbone.model,
            rank=rank,
            alpha=rank if alpha is None else alpha,
            dropout=dropout,
        )
        mark_lora_trainable(self.backbone.model)

    def forward(self, batch: dict[str, Any], feature_kind: FeatureKind) -> EncodedFeatures:
        if "image" not in batch:
            raise RuntimeError("LoRAEncoder requires online image batches; cached features cannot update LoRA weights.")
        return _encode_images(self.backbone, batch["image"], feature_kind)

    def metadata(self) -> dict[str, Any]:
        metadata = super().metadata()
        metadata.update({"lora_rank": self.rank, "lora_linear_layers": self.replaced_layers})
        return metadata


class FullEncoder(EncoderAdapter):
    """Compatibility strategy for the pre-existing full fine-tuning CLI option."""

    tuning = "full"

    def __init__(self, name: str) -> None:
        super().__init__()
        self.backbone, self.spec = build_encoder(name, frozen=False)

    def forward(self, batch: dict[str, Any], feature_kind: FeatureKind) -> EncodedFeatures:
        if "image" not in batch:
            raise RuntimeError("FullEncoder requires online image batches.")
        return _encode_images(self.backbone, batch["image"], feature_kind)


def _encode_images(backbone: nn.Module, images: torch.Tensor, feature_kind: FeatureKind) -> EncodedFeatures:
    if feature_kind == "tokens":
        return EncodedFeatures(tokens=backbone(images))
    intermediates = backbone.forward_dpt_intermediates(images)
    if len(intermediates) != 4:
        raise RuntimeError(f"DPT requires four intermediate features, got {len(intermediates)}.")
    feature_maps = torch.stack([feature_map for _, feature_map in intermediates], dim=1)
    cls_values = [cls_token for cls_token, _ in intermediates]
    class_tokens = None
    if all(value is not None for value in cls_values):
        class_tokens = torch.stack([value for value in cls_values if value is not None], dim=1)
    elif any(value is not None for value in cls_values):
        raise RuntimeError("Encoder returned CLS tokens for only a subset of DPT intermediates.")
    return EncodedFeatures(intermediates=feature_maps, class_tokens=class_tokens)


def build_encoder_adapter(name: str, tuning: str, *, cached: bool = False) -> EncoderAdapter:
    if tuning == "frozen":
        return FrozenEncoder.cached() if cached else FrozenEncoder.from_name(name)
    if tuning == "full":
        return FullEncoder(name)
    if tuning.startswith("lora"):
        return LoRAEncoder(name, rank=int(tuning.removeprefix("lora")))
    raise ValueError(f"Unknown encoder tuning: {tuning}")
