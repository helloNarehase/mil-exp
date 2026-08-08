from __future__ import annotations

import json
import types

from mil.models import DPT_IMPLEMENTATION_VERSION
from mil.train import INFO_NCE_VERSION, load_completed_frozen_result
from mil.train_upperbound import load_completed_upperbound_result


def write_completed_run(run_dir, metrics: dict[str, object], checkpoint_name: str) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run_dir / checkpoint_name).write_bytes(b"checkpoint")


def test_frozen_skip_reuses_matching_runs_but_invalidates_old_nce(tmp_path) -> None:
    args = types.SimpleNamespace(seed=42, split_seed=1234, epochs=50, batch_size=8, scheduler="cosine")
    run_dir = tmp_path / "run"
    metrics = {
        "seed": 42,
        "split_seed": 1234,
        "epochs": 50,
        "batch_size": 8,
        "scheduler": "cosine",
        "objective": "nce",
    }
    write_completed_run(run_dir, metrics, "best_head.pt")

    assert load_completed_frozen_result(run_dir, "nce", args) is None
    metrics["info_nce_version"] = INFO_NCE_VERSION
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert load_completed_frozen_result(run_dir, "nce", args) == metrics


def test_upperbound_skip_invalidates_old_dpt_but_reuses_current_version(tmp_path) -> None:
    args = types.SimpleNamespace(seed=24, split_seed=1234, epochs=50, batch_size=8, scheduler="cosine")
    cache = {
        "dpt_feature_cache_version": "cache-v2",
        "dpt_intermediate_layers": [2, 5, 8, 11],
        "dpt_readout_type": "project",
    }
    run_dir = tmp_path / "run"
    metrics = {
        "seed": 24,
        "split_seed": 1234,
        "epochs": 50,
        "batch_size": 8,
        "scheduler": "cosine",
        "head": "dpt",
    }
    write_completed_run(run_dir, metrics, "best_seg_head.pt")

    assert load_completed_upperbound_result(run_dir, "dpt", cache, args) is None
    metrics.update(
        {
            "dpt_implementation_version": DPT_IMPLEMENTATION_VERSION,
            "dpt_feature_cache_version": "cache-v2",
            "dpt_intermediate_layers": [2, 5, 8, 11],
            "dpt_readout_type": "project",
        }
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert load_completed_upperbound_result(run_dir, "dpt", cache, args) == metrics
