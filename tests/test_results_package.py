from __future__ import annotations

import json
from pathlib import Path

from analysis.analyze_regimes import build_results_package


def _write_metrics(root: Path, relative: str, **metrics: object) -> None:
    path = root / relative / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics), encoding="utf-8")


def test_package_collects_all_regimes_and_preserves_metrics(tmp_path: Path) -> None:
    common = {"split_seed": 1234, "history": [{"epoch": 1, "loss": 0.5}]}
    _write_metrics(tmp_path, "outputs/runs/a", seed=42, **common)
    _write_metrics(
        tmp_path,
        "outputs_finetune/runs/b",
        seed=24,
        tuning="frozen",
        **common,
    )
    _write_metrics(
        tmp_path,
        "outputs_finetune/runs/c",
        seed=12,
        tuning="lora4",
        **common,
    )
    _write_metrics(tmp_path, "outputs_upperbound/runs/d", seed=42, **common)

    package = build_results_package(tmp_path, {"regime_summary": []})

    assert package["schema_version"] == 1
    assert package["protocol"] == {
        "experiment_seeds": [12, 24, 42],
        "split_seeds": [1234],
        "split_is_fixed": True,
        "primary_endpoint": "positive-sample test pixel IoU at validation-selected threshold",
        "nce_variants": {
            "nce": "seeded_random_without_replacement",
            "nce_balanced": "balanced_50_50_with_epoch_resampling",
            "nce_direct": "seeded_random_without_replacement; identity projection",
        },
        "sigreg_variants": {
            "lejepa": "learned 128d projection; fixed 128-token budget",
            "lejepa_direct": "identity 512d projection; all tokens",
        },
    }
    assert package["coverage"] == {
        "run_count": 4,
        "regime_counts": {"fz": 1, "lora4": 1, "online-frozen": 1, "upperbound-frozen": 1},
    }
    assert {run["regime"] for run in package["runs"]} == {
        "fz",
        "online-frozen",
        "lora4",
        "upperbound-frozen",
    }
    assert all(run["metrics"]["history"] == common["history"] for run in package["runs"])
