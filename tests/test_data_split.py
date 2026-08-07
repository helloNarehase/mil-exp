from __future__ import annotations

from mil.data import DEFAULT_SPLIT_SEED, _stratified_fallback_split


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
