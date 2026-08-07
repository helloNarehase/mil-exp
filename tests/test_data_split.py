from __future__ import annotations

from mil.data import DEFAULT_SPLIT_SEED, StratifiedBatchSampler, _stratified_fallback_split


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


def test_stratified_batches_use_every_sample_once_and_mix_classes() -> None:
    labels = [0] * 21 + [1] * 107
    sampler = StratifiedBatchSampler(labels, batch_size=8, seed=42)

    batches = list(sampler)

    assert len(batches) == 16
    assert all(len(batch) == 8 for batch in batches)
    assert sorted(index for batch in batches for index in batch) == list(range(128))
    assert all({labels[index] for index in batch} == {0, 1} for batch in batches)


def test_stratified_batch_order_is_reproducible_after_reset() -> None:
    labels = [0] * 21 + [1] * 107
    sampler = StratifiedBatchSampler(labels, batch_size=8, seed=24)
    first = list(sampler)

    sampler.reset(24)

    assert list(sampler) == first
