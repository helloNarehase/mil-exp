from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from timm.models.vision_transformer import VisionTransformer

import mil.train as train_module
from mil.data import TileRecord
from mil.encoder_adapters import EncodedFeatures, EncoderAdapter
from mil.encoders import EncoderSpec, TimmPatchEncoder, requested_encoder_specs
from mil.heads import DPTHead as DPTSegHead
from mil.trainer import ExperimentModel


class RecordingSegmentationDecoder(nn.Module):
    instance: "RecordingSegmentationDecoder | None" = None

    def __init__(self, **kwargs) -> None:
        super().__init__()
        self.kwargs = kwargs
        self.received: list[tuple[torch.Tensor | None, torch.Tensor]] | None = None
        RecordingSegmentationDecoder.instance = self

    def forward(
        self,
        intermediates: list[tuple[torch.Tensor | None, torch.Tensor]],
        image_size: tuple[int, int],
    ) -> torch.Tensor:
        self.received = intermediates
        logits = sum(feature.mean(dim=1, keepdim=True) for _, feature in intermediates)
        return F.interpolate(logits, size=image_size, mode="bilinear", align_corners=False)


def install_fake_tips_decoder(monkeypatch: pytest.MonkeyPatch) -> None:
    tips = types.ModuleType("tips")
    pytorch = types.ModuleType("tips.pytorch")
    decoders = types.ModuleType("tips.pytorch.decoders")
    decoders.SegmentationDecoder = RecordingSegmentationDecoder
    tips.pytorch = pytorch
    pytorch.decoders = decoders
    monkeypatch.setitem(sys.modules, "tips", tips)
    monkeypatch.setitem(sys.modules, "tips.pytorch", pytorch)
    monkeypatch.setitem(sys.modules, "tips.pytorch.decoders", decoders)


def test_dpt_passes_four_distinct_intermediates_and_actual_cls_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_tips_decoder(monkeypatch)
    model = DPTSegHead(input_dim=32, grid_size=(4, 4), output_size=(16, 16), hidden_dim=8)
    features = torch.stack([torch.full((2, 32, 4, 4), float(index)) for index in range(4)], dim=1)
    class_tokens = torch.stack([torch.full((2, 32), float(index + 10)) for index in range(4)], dim=1)

    logits = model(features, class_tokens)["seg_logits"]

    decoder = RecordingSegmentationDecoder.instance
    assert decoder is not None
    assert decoder.kwargs["post_process_channels"] == (4, 8, 16, 32)
    assert logits.shape == (2, 16, 16)
    assert decoder.received is not None
    for index, (received_cls, received_feature) in enumerate(decoder.received):
        torch.testing.assert_close(received_cls, class_tokens[:, index])
        torch.testing.assert_close(received_feature, features[:, index])


def test_dpt_rejects_a_single_repeated_final_feature_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_tips_decoder(monkeypatch)
    model = DPTSegHead(input_dim=32, grid_size=(4, 4), output_size=(16, 16), hidden_dim=8)

    with pytest.raises(ValueError, match="feature maps shaped"):
        model(torch.randn(2, 16, 32))
    with pytest.raises(ValueError, match="actual CLS tokens"):
        model(torch.randn(2, 4, 32, 4, 4))


def test_dpt_uses_ignore_readout_for_a_backbone_without_cls(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_tips_decoder(monkeypatch)
    model = DPTSegHead(
        input_dim=32,
        grid_size=(4, 4),
        output_size=(16, 16),
        hidden_dim=8,
        readout_type="ignore",
    )

    logits = model(torch.randn(2, 4, 32, 4, 4))["seg_logits"]

    decoder = RecordingSegmentationDecoder.instance
    assert decoder is not None
    assert decoder.kwargs["readout_type"] == "ignore"
    assert logits.shape == (2, 16, 16)
    assert decoder.received is not None
    assert all(cls_token is None for cls_token, _ in decoder.received)


def test_online_dpt_keeps_intermediate_encoder_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_tips_decoder(monkeypatch)

    class DifferentiableEncoder(EncoderAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.tuning = "test"
            self.spec = None
            self.scale = nn.Parameter(torch.tensor(1.0))

        def forward(self, batch, feature_kind):
            images = batch["image"]
            base = images.mean(dim=1, keepdim=True).repeat(1, 32, 1, 1) * self.scale
            features = torch.stack([base + index for index in range(4)], dim=1)
            class_tokens = torch.stack([base.mean(dim=(2, 3)) for _ in range(4)], dim=1)
            return EncodedFeatures(intermediates=features, class_tokens=class_tokens)

    encoder = DifferentiableEncoder()
    head = DPTSegHead(input_dim=32, grid_size=(4, 4), output_size=(8, 8), hidden_dim=8)
    model = ExperimentModel(encoder, head)

    model({"image": torch.randn(2, 3, 4, 4)})["seg_logits"].mean().backward()

    assert encoder.scale.grad is not None


def test_backbone_dpt_layer_taps_are_fixed_by_architecture_depth() -> None:
    specs = requested_encoder_specs()
    for name, spec in specs.items():
        expected = (5, 11, 17, 22) if name == "pe-lang" else (2, 5, 8, 11)
        assert spec.dpt_intermediate_layers == expected
        expected_readout = "ignore" if name == "siglip" else "project"
        assert spec.dpt_readout_type == expected_readout


@pytest.mark.parametrize("class_token,readout_type", [(True, "project"), (False, "ignore")])
def test_timm_intermediate_adapter_respects_prefix_token_availability(
    class_token: bool,
    readout_type: str,
) -> None:
    wrapper = TimmPatchEncoder.__new__(TimmPatchEncoder)
    nn.Module.__init__(wrapper)
    wrapper.spec = types.SimpleNamespace(
        name="tiny-vit",
        dpt_intermediate_layers=(0, 1, 2, 3),
        dpt_readout_type=readout_type,
    )
    wrapper.model = VisionTransformer(
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=4,
        num_heads=4,
        class_token=class_token,
        global_pool="token" if class_token else "avg",
    )

    intermediates = wrapper.forward_dpt_intermediates(torch.randn(2, 3, 32, 32))

    assert len(intermediates) == 4
    assert all(feature.shape == (2, 32, 4, 4) for _, feature in intermediates)
    if class_token:
        assert all(cls_token is not None and cls_token.shape == (2, 32) for cls_token, _ in intermediates)
    else:
        assert all(cls_token is None for cls_token, _ in intermediates)


def test_dpt_cache_contains_four_maps_cls_tokens_and_reusable_final_features(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    image_path = tmp_path / "tile.png"
    Image.new("RGB", (16, 16), color=(128, 128, 128)).save(image_path)
    records = [
        TileRecord(index, f"tile-{index}.png", image_path, index % 2, 16, 16, split)
        for index, split in enumerate(("train", "val", "test"), start=1)
    ]
    spec = EncoderSpec(
        name="fake",
        source="timm",
        model_id="fake",
        feature_dim=8,
        patch_size=8,
        image_size=16,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        dpt_intermediate_layers=(0, 1, 2, 3),
        dpt_readout_type="project",
    )

    class FakeEncoder(nn.Module):
        def forward_dpt_intermediates(self, images: torch.Tensor):
            batch = images.shape[0]
            return [
                (
                    torch.full((batch, 8), float(index), device=images.device),
                    torch.full((batch, 8, 2, 2), float(index), device=images.device),
                )
                for index in range(4)
            ]

    monkeypatch.setattr(train_module, "requested_encoder_specs", lambda: {"fake": spec})
    monkeypatch.setattr(train_module, "build_encoder", lambda name: (FakeEncoder(), spec))
    monkeypatch.setattr(train_module, "build_records", lambda data_root, split_seed: (records, {}, "test"))
    monkeypatch.setattr(
        train_module,
        "build_mask_by_image",
        lambda coco: {record.image_id: np.ones((16, 16), dtype=np.uint8) for record in records},
    )
    args = types.SimpleNamespace(
        img_size=0,
        output_dir=tmp_path / "outputs",
        split_seed=1234,
        force_cache=False,
        data_root=tmp_path,
        feature_batch_size=2,
        num_workers=0,
    )

    cache = train_module.extract_or_load_dpt_features("fake", args, torch.device("cpu"))

    assert cache["features"].shape == (3, 4, 8, 2, 2)
    assert cache["class_tokens"].shape == (3, 4, 8)
    assert cache["dpt_intermediate_layers"] == [0, 1, 2, 3]
    standard = torch.load(
        train_module.feature_cache_path(args.output_dir, "fake", 16, 1234),
        map_location="cpu",
        weights_only=False,
    )
    assert standard["features"].shape == (3, 4, 8)
    torch.testing.assert_close(standard["features"], torch.full((3, 4, 8), 3.0, dtype=torch.float16))
