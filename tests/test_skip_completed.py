from __future__ import annotations

import json
import types

from mil.models import DPT_IMPLEMENTATION_VERSION
from mil.projectors import INFO_NCE_DIRECT_VERSION
from mil.train import INFO_NCE_VERSION, load_completed_frozen_result
from mil.train_finetune import load_completed_result
from mil.train_upperbound import load_completed_upperbound_result
from mil.utils import REPRODUCIBILITY_VERSION


def write_completed_run(run_dir, metrics: dict[str, object]) -> None:
    run_dir.mkdir(parents=True)
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run_dir / "checkpoint_index.json").write_text('{"best_epoch": 1}', encoding="utf-8")


def test_frozen_skip_reuses_matching_runs_but_invalidates_old_nce(tmp_path) -> None:
    args = types.SimpleNamespace(
        seed=42, split_seed=1234, epochs=50, batch_size=8, scheduler="cosine",
        objective_weight=0.1, weight_decay=1e-4, lr=3e-4,
    )
    run_dir = tmp_path / "run"
    metrics = {
        "seed": 42,
        "split_seed": 1234,
        "epochs": 50,
        "batch_size": 8,
        "scheduler": "cosine",
        "objective": "nce",
        "objective_weight": 0.1,
        "weight_decay": 1e-4,
        "lr": 3e-4,
    }
    write_completed_run(run_dir, metrics)

    assert load_completed_frozen_result(run_dir, "nce", args) is None
    metrics["info_nce_version"] = INFO_NCE_VERSION
    metrics["reproducibility_version"] = REPRODUCIBILITY_VERSION
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert load_completed_frozen_result(run_dir, "nce", args) == metrics


def test_upperbound_skip_invalidates_old_dpt_but_reuses_current_version(tmp_path) -> None:
    args = types.SimpleNamespace(
        seed=24, split_seed=1234, epochs=50, batch_size=8, scheduler="cosine",
        lr=3e-4, weight_decay=1e-4, bce_weight=1.0, dice_weight=1.0,
    )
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
        "tuning": "frozen",
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "bce_weight": 1.0,
        "dice_weight": 1.0,
    }
    write_completed_run(run_dir, metrics)

    assert load_completed_upperbound_result(run_dir, "dpt", "frozen", cache, args) is None
    metrics.update(
        {
            "dpt_implementation_version": DPT_IMPLEMENTATION_VERSION,
            "dpt_feature_cache_version": "cache-v2",
            "dpt_intermediate_layers": [2, 5, 8, 11],
            "dpt_readout_type": "project",
            "reproducibility_version": REPRODUCIBILITY_VERSION,
        }
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    assert load_completed_upperbound_result(run_dir, "dpt", "frozen", cache, args) == metrics


def test_finetune_skip_distinguishes_direct_and_projected_nce(tmp_path) -> None:
    run_dir = tmp_path / "direct"
    run_dir.mkdir()
    metrics = {
        "batch_size": 8,
        "grad_accum_steps": 1,
        "objective": "nce_direct",
        "info_nce_version": INFO_NCE_DIRECT_VERSION,
        "reproducibility_version": REPRODUCIBILITY_VERSION,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    assert load_completed_result(run_dir, False, 8, 1, "nce_direct") == metrics
    assert load_completed_result(run_dir, False, 8, 1, "nce") is None
