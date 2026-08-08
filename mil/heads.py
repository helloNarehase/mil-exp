from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch
import torch.nn.functional as F
from nystrom_attention import NystromAttention
from torch import nn

if TYPE_CHECKING:
    from .encoder_adapters import EncodedFeatures


DPT_IMPLEMENTATION_VERSION = "tipsv2_four_intermediate_features_v2"


class Head(nn.Module):
    """A task head that declares which encoder representation it consumes."""

    name: ClassVar[str]
    task_type: ClassVar[str]
    feature_kind: ClassVar[str]

    def forward_encoded(self, encoded: EncodedFeatures) -> dict[str, torch.Tensor]:
        raise NotImplementedError


class ABMIL(Head):
    name = "abmil"
    task_type = "mil"
    feature_kind = "tokens"

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        attention_dim: int = 128,
        num_classes: int = 2,
        gated: bool = True,
    ) -> None:
        super().__init__()
        self.feature_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.attention_v = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh())
        self.attention_u = (
            nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Sigmoid()) if gated else None
        )
        self.attention_w = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.feature_proj(features)
        attention_features = self.attention_v(hidden)
        if self.attention_u is not None:
            attention_features = attention_features * self.attention_u(hidden)
        attention = F.softmax(self.attention_w(attention_features).squeeze(-1), dim=1)
        bag = torch.bmm(attention.unsqueeze(1), hidden).squeeze(1)
        return {"logits": self.classifier(bag), "attention": attention, "feat": hidden}

    def forward_encoded(self, encoded: EncodedFeatures) -> dict[str, torch.Tensor]:
        return self(encoded.require_tokens())


class PPEG(nn.Module):
    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, _, channels = x.shape
        cls_token, feat_token = x[:, 0], x[:, 1:]
        feature_map = feat_token.transpose(1, 2).reshape(batch, channels, height, width)
        encoded = self.proj(feature_map) + feature_map + self.proj1(feature_map) + self.proj2(feature_map)
        return torch.cat((cls_token.unsqueeze(1), encoded.flatten(2).transpose(1, 2)), dim=1)


class TransLayer(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(
            dim=dim,
            dim_head=dim // num_heads,
            heads=num_heads,
            num_landmarks=dim // 2,
            pinv_iterations=6,
            residual=True,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attn(self.norm(x))


class TransMIL(Head):
    name = "transmil"
    task_type = "mil"
    feature_kind = "tokens"

    def __init__(self, input_dim: int, hidden_dim: int = 512, num_classes: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.layer1 = TransLayer(hidden_dim)
        self.pos_layer = PPEG(hidden_dim)
        self.layer2 = TransLayer(hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.fc1(features.float())
        batch, num_tokens, _ = hidden.shape
        side = int(math.ceil(math.sqrt(num_tokens)))
        missing = side * side - num_tokens
        if missing:
            hidden = torch.cat([hidden, hidden[:, :missing]], dim=1)
        hidden = torch.cat((self.cls_token.expand(batch, -1, -1), hidden), dim=1)
        hidden = self.layer1(hidden)
        hidden = self.pos_layer(hidden, side, side)
        hidden = self.norm(self.layer2(hidden))
        token_features = hidden[:, 1 : 1 + side * side][:, :num_tokens]
        return {
            "logits": self.classifier(hidden[:, 0]),
            "attention": torch.sigmoid(self.classifier(token_features)[..., 1]),
            "feat": token_features,
        }

    def forward_encoded(self, encoded: EncodedFeatures) -> dict[str, torch.Tensor]:
        return self(encoded.require_tokens())


class PatchSeg(Head):
    name = "patchseg"
    task_type = "segmentation"
    feature_kind = "tokens"
    target_key = "mask"

    def __init__(self, input_dim: int, grid_size: tuple[int, int], hidden_dim: int = 512) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.net(features.float()).squeeze(-1).reshape(-1, *self.grid_size)
        return {"seg_logits": logits, "attention": torch.sigmoid(logits)}

    def forward_encoded(self, encoded: EncodedFeatures) -> dict[str, torch.Tensor]:
        return self(encoded.require_tokens())


class DPTHead(Head):
    name = "dpt"
    task_type = "segmentation"
    feature_kind = "intermediates"
    target_key = "pixel_mask"

    def __init__(
        self,
        input_dim: int,
        grid_size: tuple[int, int],
        output_size: tuple[int, int],
        hidden_dim: int = 256,
        readout_type: str = "project",
    ) -> None:
        super().__init__()
        root = Path(__file__).resolve().parents[1]
        base_models_root = Path(os.environ.get("BASE_MODELS_ROOT", root / "base_models")).expanduser().resolve()
        tipsv2_path = str(base_models_root / "tipsv2")
        if tipsv2_path not in sys.path:
            sys.path.insert(0, tipsv2_path)
        from tips.pytorch.decoders import SegmentationDecoder

        if readout_type not in {"project", "ignore"}:
            raise ValueError(f"Unsupported DPT readout type: {readout_type}")
        self.grid_size = grid_size
        self.output_size = output_size
        self.readout_type = readout_type
        self.decoder = SegmentationDecoder(
            num_classes=1,
            input_embed_dim=input_dim,
            channels=hidden_dim,
            post_process_channels=(input_dim // 8, input_dim // 4, input_dim // 2, input_dim),
            readout_type=readout_type,
        )

    def forward(
        self,
        features: torch.Tensor,
        class_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 5 or features.shape[1] != 4:
            raise ValueError(
                "DPT requires feature maps shaped (batch, 4, channels, height, width), "
                f"got {tuple(features.shape)}."
            )
        if self.readout_type == "project":
            if class_tokens is None or class_tokens.ndim != 3 or class_tokens.shape[1] != 4:
                shape = None if class_tokens is None else tuple(class_tokens.shape)
                raise ValueError(f"DPT requires actual CLS tokens shaped (batch, 4, channels), got {shape}.")
            if features.shape[:2] != class_tokens.shape[:2] or features.shape[2] != class_tokens.shape[2]:
                raise ValueError(
                    f"DPT feature/CLS dimensions disagree: {tuple(features.shape)} vs {tuple(class_tokens.shape)}."
                )
        if tuple(features.shape[-2:]) != self.grid_size:
            raise ValueError(
                f"DPT feature grid {tuple(features.shape[-2:])} does not match configured {self.grid_size}."
            )
        intermediates = [
            (None if class_tokens is None else class_tokens[:, index].float(), features[:, index].float())
            for index in range(4)
        ]
        logits = self.decoder(intermediates, image_size=self.output_size).squeeze(1)
        return {"seg_logits": logits, "attention": torch.sigmoid(logits)}

    def forward_encoded(self, encoded: EncodedFeatures) -> dict[str, torch.Tensor]:
        return self(encoded.require_intermediates(), encoded.class_tokens)


# Compatibility names for existing analysis/evaluation imports.
ABMILHead = ABMIL
TransMILHead = TransMIL
PatchSegHead = PatchSeg
DPTSegHead = DPTHead


def build_head(name: str, input_dim: int) -> Head:
    if name == "abmil":
        return ABMIL(input_dim)
    if name == "transmil":
        return TransMIL(input_dim)
    raise ValueError(f"Unknown MIL model: {name}")


def build_seg_head(
    name: str,
    input_dim: int,
    grid_size: tuple[int, int],
    output_size: tuple[int, int] | None = None,
    dpt_readout_type: str = "project",
) -> Head:
    if name == "patchseg":
        return PatchSeg(input_dim, grid_size)
    if name == "dpt":
        return DPTHead(input_dim, grid_size, output_size or grid_size, readout_type=dpt_readout_type)
    raise ValueError(f"Unknown segmentation head: {name}")
