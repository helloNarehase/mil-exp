from __future__ import annotations

import contextlib
import io
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .utils import project_root


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    source: str
    model_id: str
    feature_dim: int
    patch_size: int
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    repo_dir: Path | None = None
    weights_path: Path | None = None

    @property
    def available(self) -> bool:
        if self.source == "eupe":
            return bool(self.repo_dir and self.repo_dir.exists() and self.weights_path and self.weights_path.exists())
        if self.source == "tipsv2":
            return bool(self.repo_dir and self.repo_dir.exists() and self.weights_path and self.weights_path.exists())
        if self.source == "timm":
            return True
        return False


def requested_encoder_specs() -> dict[str, EncoderSpec]:
    root = project_root()
    base_models_root = Path(os.environ.get("BASE_MODELS_ROOT", root / "base_models")).expanduser().resolve()
    return {
        "eupe_vitb16": EncoderSpec(
            name="eupe_vitb16",
            source="eupe",
            model_id="eupe_vitb16",
            feature_dim=768,
            patch_size=16,
            image_size=256,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
            repo_dir=base_models_root / "eupe" / "EUPE",
            weights_path=base_models_root / "eupe" / "weights" / "EUPE-ViT-B.pt",
        ),
        "dinov3": EncoderSpec(
            name="dinov3",
            source="timm",
            model_id="vit_base_patch16_dinov3.lvd1689m",
            feature_dim=768,
            patch_size=16,
            image_size=256,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
        "tipsv2": EncoderSpec(
            name="tipsv2",
            source="tipsv2",
            model_id="tips_v2_oss_b14",
            feature_dim=768,
            patch_size=14,
            image_size=448,
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
            repo_dir=base_models_root / "tipsv2",
            weights_path=base_models_root
            / "tipsv2"
            / "tips"
            / "pytorch"
            / "checkpoints"
            / "tips_v2_oss_b14_vision.npz",
        ),
        "pe-core": EncoderSpec(
            name="pe-core",
            source="timm",
            model_id="vit_pe_core_base_patch16_224.fb",
            feature_dim=768,
            patch_size=16,
            image_size=224,
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
        "pe-lang": EncoderSpec(
            name="pe-lang",
            source="timm",
            model_id="vit_pe_lang_large_patch14_448.fb",
            feature_dim=1024,
            patch_size=14,
            image_size=448,
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
        "clip": EncoderSpec(
            name="clip",
            source="timm",
            model_id="vit_base_patch16_clip_224.openai",
            feature_dim=768,
            patch_size=16,
            image_size=224,
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
        "siglip": EncoderSpec(
            name="siglip",
            source="timm",
            model_id="vit_base_patch16_siglip_224.v2_webli",
            feature_dim=768,
            patch_size=16,
            image_size=224,
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    }


def available_encoders() -> dict[str, EncoderSpec]:
    return {name: spec for name, spec in requested_encoder_specs().items() if spec.available}


class EUPEViTB16Encoder(nn.Module):
    def __init__(self, spec: EncoderSpec, frozen: bool = True) -> None:
        super().__init__()
        self.spec = spec
        if spec.repo_dir is None or spec.weights_path is None:
            raise ValueError("EUPE requires a local repository and weights path.")
        if os.environ.get("MIL_VERBOSE_ENCODERS") == "1":
            self.model = torch.hub.load(
                str(spec.repo_dir),
                "eupe_vitb16",
                source="local",
                weights=str(spec.weights_path),
            )
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                self.model = torch.hub.load(
                    str(spec.repo_dir),
                    "eupe_vitb16",
                    source="local",
                    weights=str(spec.weights_path),
                )
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(not frozen)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.model.forward_features(images)
        return outputs["x_norm_patchtokens"]


class TimmPatchEncoder(nn.Module):
    def __init__(self, spec: EncoderSpec, frozen: bool = True) -> None:
        super().__init__()
        import timm

        self.spec = spec
        self.model = timm.create_model(spec.model_id, pretrained=True, num_classes=0)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(not frozen)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.model.forward_features(images)
        if isinstance(outputs, dict):
            if "x_norm_patchtokens" in outputs:
                return outputs["x_norm_patchtokens"]
            for key in ("features", "tokens", "x"):
                if key in outputs and isinstance(outputs[key], torch.Tensor):
                    outputs = outputs[key]
                    break
        if not isinstance(outputs, torch.Tensor):
            raise TypeError(f"Unsupported timm output type for {self.spec.name}: {type(outputs)!r}")
        if outputs.ndim == 4:
            return outputs.flatten(2).transpose(1, 2)
        if outputs.ndim == 3:
            prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 1) or 0)
            return outputs[:, prefix_tokens:, :]
        raise ValueError(f"Unsupported timm output shape for {self.spec.name}: {tuple(outputs.shape)}")


class TipsV2PatchEncoder(nn.Module):
    def __init__(self, spec: EncoderSpec, frozen: bool = True) -> None:
        super().__init__()
        self.spec = spec
        if spec.repo_dir is None or spec.weights_path is None or not spec.weights_path.exists():
            raise FileNotFoundError(f"TIPSv2 checkpoint is missing: {spec.weights_path}")
        sys.path.insert(0, str(spec.repo_dir))
        from tips.pytorch import image_encoder

        self.model = image_encoder.vit_base(
            img_size=spec.image_size,
            patch_size=spec.patch_size,
            ffn_layer="mlp",
            block_chunks=0,
            init_values=1.0,
            interpolate_antialias=True,
            interpolate_offset=0.0,
        )
        checkpoint = dict(np.load(spec.weights_path, allow_pickle=False))
        state_dict = {key: torch.tensor(value) for key, value in checkpoint.items()}
        self.model.load_state_dict(state_dict)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(not frozen)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        outputs = self.model.forward_features(images)
        return outputs["x_norm_patchtokens"]


def build_encoder(name: str, frozen: bool = True) -> tuple[nn.Module, EncoderSpec]:
    specs = requested_encoder_specs()
    if name not in specs:
        available = ", ".join(sorted(specs)) or "none"
        raise ValueError(f"Unknown encoder '{name}'. Supported requested encoders: {available}.")
    spec = specs[name]
    if not spec.available:
        raise FileNotFoundError(
            f"Encoder '{name}' is configured but required local files are missing. "
            f"Expected checkpoint: {spec.weights_path}"
        )
    if name == "eupe_vitb16":
        return EUPEViTB16Encoder(spec, frozen=frozen), spec
    if spec.source == "timm":
        return TimmPatchEncoder(spec, frozen=frozen), spec
    if spec.source == "tipsv2":
        return TipsV2PatchEncoder(spec, frozen=frozen), spec
    raise ValueError(f"Unsupported encoder: {name}")
