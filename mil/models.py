from __future__ import annotations

import math
import os

import torch
import torch.nn.functional as F
from nystrom_attention import NystromAttention
from torch import nn


DPT_IMPLEMENTATION_VERSION = "tipsv2_four_intermediate_features_v2"


class ABMILHead(nn.Module):
    """Attention-based MIL head adapted from Ilse et al. for frozen patch tokens."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        attention_dim: int = 128,
        num_classes: int = 2,
        gated: bool = True,
    ) -> None:
        super().__init__()
        self.gated = gated
        self.feature_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.attention_v = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Tanh())
        if gated:
            self.attention_u = nn.Sequential(nn.Linear(hidden_dim, attention_dim), nn.Sigmoid())
        else:
            self.attention_u = None
        self.attention_w = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.feature_proj(features)
        a = self.attention_v(h)
        if self.attention_u is not None:
            a = a * self.attention_u(h)
        attn_logits = self.attention_w(a).squeeze(-1)
        attention = F.softmax(attn_logits, dim=1)
        bag = torch.bmm(attention.unsqueeze(1), h).squeeze(1)
        logits = self.classifier(bag)
        return {"logits": logits, "attention": attention, "feat": h}


class PPEG(nn.Module):
    """Pyramid position encoding generator from TransMIL."""

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 7 // 2, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 5 // 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 3 // 2, groups=dim)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, _, channels = x.shape
        cls_token, feat_token = x[:, 0], x[:, 1:]
        cnn_feat = feat_token.transpose(1, 2).reshape(batch, channels, height, width)
        x = self.proj(cnn_feat) + cnn_feat + self.proj1(cnn_feat) + self.proj2(cnn_feat)
        x = x.flatten(2).transpose(1, 2)
        return torch.cat((cls_token.unsqueeze(1), x), dim=1)


class TransLayer(nn.Module):
    """TransMIL transformer block using Nyström self-attention."""

    def __init__(self, dim: int = 512, num_heads: int = 8, dropout: float = 0.1, num_landmarks: int | None = None) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(
            dim=dim,
            dim_head=dim // num_heads,
            heads=num_heads,
            num_landmarks=num_landmarks or dim // 2,
            pinv_iterations=6,
            residual=True,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attn(self.norm(x))


class TransMILHead(nn.Module):
    """TransMIL head adapted from Shao et al. for frozen patch tokens."""

    def __init__(self, input_dim: int, hidden_dim: int = 512, num_classes: int = 2) -> None:
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.layer1 = TransLayer(dim=hidden_dim)
        self.pos_layer = PPEG(dim=hidden_dim)
        self.layer2 = TransLayer(dim=hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.fc1(features.float())
        batch, num_tokens, _ = h.shape
        grid_h = int(math.ceil(math.sqrt(num_tokens)))
        grid_w = grid_h
        add_length = grid_h * grid_w - num_tokens
        if add_length > 0:
            h = torch.cat([h, h[:, :add_length, :]], dim=1)

        cls_tokens = self.cls_token.expand(batch, -1, -1)
        h = torch.cat((cls_tokens, h), dim=1)
        h = self.layer1(h)
        h = self.pos_layer(h, grid_h, grid_w)
        h = self.layer2(h)
        h = self.norm(h)

        cls = h[:, 0]
        logits = self.classifier(cls)
        token_logits = self.classifier(h[:, 1 : 1 + grid_h * grid_w])[:, :num_tokens, 1]
        attention = torch.sigmoid(token_logits)
        return {"logits": logits, "attention": attention, "feat": h[:, 1 : 1 + grid_h * grid_w][:, :num_tokens]}


def build_head(name: str, input_dim: int) -> nn.Module:
    if name == "abmil":
        return ABMILHead(input_dim=input_dim)
    if name == "transmil":
        return TransMILHead(input_dim=input_dim)
    raise ValueError(f"Unknown MIL model: {name}")


class PatchSegHead(nn.Module):
    """Patch-token segmentation head for supervised mask upper-bound experiments."""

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


class DPTUpBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_dim, output_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(output_dim, output_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.block(x)


class DPTSegHead(nn.Module):
    """Actual DPT-style dense decoder from Google TIPSv2 codebase over patch-token features."""

    def __init__(
        self,
        input_dim: int,
        grid_size: tuple[int, int],
        output_size: tuple[int, int],
        hidden_dim: int = 256,
        readout_type: str = "project",
    ) -> None:
        super().__init__()
        import sys
        from pathlib import Path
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
        intermediates = []
        for index in range(4):
            cls_token = None if class_tokens is None else class_tokens[:, index].float()
            intermediates.append((cls_token, features[:, index].float()))
        logits = self.decoder(intermediates, image_size=self.output_size).squeeze(1)
        return {"seg_logits": logits, "attention": torch.sigmoid(logits)}


def build_seg_head(
    name: str,
    input_dim: int,
    grid_size: tuple[int, int],
    output_size: tuple[int, int] | None = None,
    dpt_readout_type: str = "project",
) -> nn.Module:
    if name == "patchseg":
        return PatchSegHead(input_dim=input_dim, grid_size=grid_size)
    if name == "dpt":
        return DPTSegHead(
            input_dim=input_dim,
            grid_size=grid_size,
            output_size=output_size or grid_size,
            readout_type=dpt_readout_type,
        )
    raise ValueError(f"Unknown segmentation head: {name}")
