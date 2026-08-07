from __future__ import annotations

from mil.data import BalancedBatchSampler, DEFAULT_SPLIT_SEED, _stratified_fallback_split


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
