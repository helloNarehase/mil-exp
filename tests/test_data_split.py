from __future__ import annotations

from pathlib import Path

from mil.data import (
    BalancedBatchSampler,
    DEFAULT_SPLIT_SEED,
    SPATIAL_SPLIT_VERSION,
    _rectangles_overlap,
    _spatial_group_split,
    _stratified_fallback_split,
    build_records,
)


def test_default_split_seed_is_fixed() -> None:
    assert DEFAULT_SPLIT_SEED == 1234


def test_split_membership_is_deterministic_for_seed_1234() -> None:
    labels = {f"negative_{index}.tif": 0 for index in range(10)}
    labels.update({f"positive_{index}.tif": 1 for index in range(10)})

    first = _stratified_fallback_split(labels, DEFAULT_SPLIT_SEED)
    second = _stratified_fallback_split(dict(reversed(list(labels.items()))), DEFAULT_SPLIT_SEED)

    assert first == second
    assert {name: len(values) for name, values in first.items()} == {
        "train": 12,
        "val": 4,
        "test": 4,
    }
    assert not (first["train"] & first["val"])
    assert not (first["train"] & first["test"])
    assert not (first["val"] & first["test"])


def test_spatial_split_keeps_every_overlap_component_in_one_split() -> None:
    images = []
    for group, y in enumerate((0, 4096, 8192)):
        for index, x in enumerate((0, 512)):
            images.append(
                {
                    "file_name": f"group{group}_tile_y{y:05d}_x{x:05d}.tif",
                    "width": 1024,
                    "height": 1024,
                    "binary_label": index,
                }
            )

    first = _spatial_group_split(images, DEFAULT_SPLIT_SEED)
    second = _spatial_group_split(list(reversed(images)), DEFAULT_SPLIT_SEED)

    assert first == second
    assert first is not None
    membership = {name: split for split, names in first.items() for name in names}
    for group in range(3):
        assert membership[f"group{group}_tile_y{group * 4096:05d}_x00000.tif"] == membership[
            f"group{group}_tile_y{group * 4096:05d}_x00512.tif"
        ]


def test_versioned_dataset_split_has_no_cross_split_pixel_overlap() -> None:
    data_root = Path(__file__).resolve().parents[1] / "data"
    records, _, source = build_records(data_root, DEFAULT_SPLIT_SEED)

    assert source == f"spatial_{SPATIAL_SPLIT_VERSION}_seed{DEFAULT_SPLIT_SEED}"
    assert {split: sum(record.split == split for record in records) for split in ("train", "val", "test")} == {
        "train": 149,
        "val": 31,
        "test": 33,
    }
    assert all({record.label for record in records if record.split == split} == {0, 1} for split in ("train", "val", "test"))

    rectangles = []
    for record in records:
        stem = Path(record.file_name).stem
        y = int(stem.split("_y", 1)[1].split("_x", 1)[0])
        x = int(stem.rsplit("_x", 1)[1])
        rectangles.append((record.split, (x, y, record.width, record.height)))
    for index, (left_split, left) in enumerate(rectangles):
        for right_split, right in rectangles[index + 1 :]:
            assert left_split == right_split or not _rectangles_overlap(left, right)


def test_balanced_batches_have_equal_class_draws() -> None:
    labels = [0] * 21 + [1] * 107
    sampler = BalancedBatchSampler(labels, batch_size=8, seed=42)

    batches = list(sampler)

    assert len(batches) == 16
    assert all(len(batch) == 8 for batch in batches)
    assert all([labels[index] for index in batch].count(0) == 4 for batch in batches)
    assert all([labels[index] for index in batch].count(1) == 4 for batch in batches)
    assert sum(labels[index] == 0 for batch in batches for index in batch) == 64
    assert sum(labels[index] == 1 for batch in batches for index in batch) == 64


def test_balanced_batch_order_is_reproducible_after_reset() -> None:
    labels = [0] * 21 + [1] * 107
    sampler = BalancedBatchSampler(labels, batch_size=8, seed=24)
    first = list(sampler)

    sampler.reset(24)

    assert list(sampler) == first
