from __future__ import annotations

import argparse

import torch
import yaml

from mil.scratch_random import DEFAULT_ENCODERS, DEFAULT_HEADS, build_eval_loaders, write_yaml


def _cache() -> dict[str, object]:
    return {
        "features": torch.randn(6, 4, 3),
        "labels": torch.tensor([0, 1, 0, 1, 0, 1]),
        "masks": torch.zeros(6, 2, 2, dtype=torch.bool),
        "pixel_masks": torch.zeros(6, 4, 4, dtype=torch.bool),
        "file_names": [f"sample-{index}" for index in range(6)],
        "splits": ["train", "train", "val", "val", "test", "test"],
    }


def test_default_matrix_covers_every_encoder_and_head() -> None:
    assert len(DEFAULT_ENCODERS) == 7
    assert DEFAULT_HEADS == ("abmil", "transmil", "patchseg", "dpt")
    assert len(DEFAULT_ENCODERS) * len(DEFAULT_HEADS) == 28


def test_eval_loaders_cover_all_splits_without_training_shuffle() -> None:
    args = argparse.Namespace(batch_size=2, num_workers=0, seed=42)
    loaders = build_eval_loaders(_cache(), args, torch.device("cpu"))

    assert list(loaders) == ["train", "val", "test"]
    assert all(len(loader.dataset) == 2 for loader in loaders.values())
    assert all(loader.sampler.__class__.__name__ == "SequentialSampler" for loader in loaders.values())


def test_yaml_result_is_written_atomically(tmp_path) -> None:
    output = tmp_path / "scratch_random.yml"
    write_yaml(output, {"training_performed": False, "results": [{"acc": 0.5}]})

    assert yaml.safe_load(output.read_text(encoding="utf-8")) == {
        "training_performed": False,
        "results": [{"acc": 0.5}],
    }
    assert not list(tmp_path.glob(".*.tmp"))
