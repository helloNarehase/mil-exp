from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


FROZEN_PATTERN = re.compile(
    r"^(?P<backbone>.+)_(?P<head>abmil|transmil)_(?P<objective>none|nce|nce_balanced|lejepa|nce_direct|lejepa_direct)_seed(?P<seed>\d+)$"
)
UPPER_PATTERN = re.compile(
    r"^(?P<backbone>.+)_(?P<head>dpt|patchseg)_(?P<tuning>frozen|lora4|lora8)_seed(?P<seed>\d+)$"
)
LORA_PATTERN = re.compile(
    r"^(?P<backbone>.+)_(?P<head>abmil|transmil)_lora(?P<rank>4|8)_(?P<objective>none|nce|nce_balanced|lejepa|nce_direct|lejepa_direct)_seed(?P<seed>\d+)$"
)

RESULT_ROOTS = (
    ("fz", Path("outputs") / "runs"),
    ("finetune", Path("outputs_finetune") / "runs"),
    ("upperbound", Path("outputs_upperbound") / "runs"),
)


def validation_selected_iou(metrics: dict[str, Any]) -> tuple[float, float]:
    threshold = float(metrics["best_val"]["best_pix_threshold"])
    key = f"pix_iou_pos@{threshold:.2f}"
    return threshold, float(metrics["test"][key])


def _load_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _packaged_regime(source_group: str, metrics: dict[str, Any]) -> str:
    if source_group == "upperbound":
        return f"upperbound-{metrics.get('tuning', 'frozen')}"
    if source_group != "finetune":
        return source_group
    tuning = str(metrics.get("tuning", "finetune"))
    return "online-frozen" if tuning == "frozen" else tuning


def load_raw_results(root: Path) -> list[dict[str, Any]]:
    """Load every completed run without discarding history or detailed metrics."""
    results: list[dict[str, Any]] = []
    for source_group, relative_root in RESULT_ROOTS:
        for path in sorted((root / relative_root).glob("*/metrics.json")):
            metrics = _load_metrics(path)
            results.append(
                {
                    "regime": _packaged_regime(source_group, metrics),
                    "source": str(path.relative_to(root)),
                    "metrics": metrics,
                }
            )
    return results


def build_results_package(root: Path, analysis: dict[str, Any]) -> dict[str, Any]:
    runs = load_raw_results(root)
    experiment_seeds = sorted(
        {int(run["metrics"]["seed"]) for run in runs if "seed" in run["metrics"]}
    )
    split_seeds = sorted(
        {int(run["metrics"]["split_seed"]) for run in runs if "split_seed" in run["metrics"]}
    )
    regime_counts: dict[str, int] = defaultdict(int)
    for run in runs:
        regime_counts[str(run["regime"])] += 1
    return {
        "schema_version": 1,
        "protocol": {
            "experiment_seeds": experiment_seeds,
            "split_seeds": split_seeds,
            "split_is_fixed": len(split_seeds) == 1,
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
        },
        "coverage": {
            "run_count": len(runs),
            "regime_counts": dict(sorted(regime_counts.items())),
        },
        "runs": runs,
        "analysis": analysis,
    }


def load_runs(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for path in sorted((root / "outputs" / "runs").glob("*/metrics.json")):
        match = FROZEN_PATTERN.match(path.parent.name)
        if not match:
            continue
        metrics = _load_metrics(path)
        threshold, iou = validation_selected_iou(metrics)
        row = match.groupdict()
        rows.append(
            {
                "regime": "fz",
                "backbone": row["backbone"],
                "head": row["head"],
                "objective": row["objective"],
                "rank": None,
                "seed": int(row["seed"]),
                "test_pixel_iou": iou,
                "val_selected_threshold": threshold,
                "test_bag_acc": float(metrics["test"]["acc"]),
                "source": str(path.relative_to(root)),
            }
        )

    for path in sorted((root / "outputs_upperbound" / "runs").glob("*/metrics.json")):
        match = UPPER_PATTERN.match(path.parent.name)
        if not match:
            continue
        metrics = _load_metrics(path)
        threshold, iou = validation_selected_iou(metrics)
        row = match.groupdict()
        rows.append(
            {
                "regime": f"upperbound-{row['tuning']}",
                "backbone": row["backbone"],
                "head": row["head"],
                "objective": "dense_mask",
                "rank": None,
                "seed": int(row["seed"]),
                "test_pixel_iou": iou,
                "val_selected_threshold": threshold,
                "test_bag_acc": None,
                "source": str(path.relative_to(root)),
            }
        )

    for path in sorted((root / "outputs_finetune" / "runs").glob("*/metrics.json")):
        match = LORA_PATTERN.match(path.parent.name)
        if not match:
            continue
        metrics = _load_metrics(path)
        threshold, iou = validation_selected_iou(metrics)
        row = match.groupdict()
        rank = int(row["rank"])
        rows.append(
            {
                "regime": f"lora{rank}",
                "backbone": row["backbone"],
                "head": row["head"],
                "objective": row["objective"],
                "rank": rank,
                "seed": int(row["seed"]),
                "test_pixel_iou": iou,
                "val_selected_threshold": threshold,
                "test_bag_acc": float(metrics["test"]["acc"]),
                "source": str(path.relative_to(root)),
            }
        )

    return rows


def summarize(values: Iterable[float]) -> dict[str, float | int | None]:
    vals = list(values)
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": statistics.fmean(vals),
        "sd": statistics.stdev(vals) if len(vals) > 1 else None,
        "min": min(vals),
        "max": max(vals),
    }


def grouped_summary(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(float(row["test_pixel_iou"]))
    result = []
    for group, values in sorted(groups.items()):
        result.append({**dict(zip(keys, group)), **summarize(values)})
    return result


def paired_differences(rows: list[dict[str, Any]], candidate: str, baseline: str = "fz") -> list[dict[str, Any]]:
    key_fields = ("backbone", "head", "objective", "seed")
    baseline_rows = {
        tuple(row[field] for field in key_fields): row
        for row in rows
        if row["regime"] == baseline
    }
    result = []
    for row in rows:
        if row["regime"] != candidate:
            continue
        key = tuple(row[field] for field in key_fields)
        base = baseline_rows.get(key)
        if base is None:
            continue
        result.append(
            {
                **{field: row[field] for field in key_fields},
                "candidate": candidate,
                "baseline": baseline,
                "candidate_iou": row["test_pixel_iou"],
                "baseline_iou": base["test_pixel_iou"],
                "delta_iou": row["test_pixel_iou"] - base["test_pixel_iou"],
            }
        )
    return result


def summarize_pairs(pairs: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in pairs:
        groups[tuple(row[key] for key in keys)].append(float(row["delta_iou"]))
    result = []
    for group, values in sorted(groups.items()):
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if len(values) > 1 else None
        sem = sd / math.sqrt(len(values)) if sd is not None else None
        result.append(
            {
                **dict(zip(keys, group)),
                "n_pairs": len(values),
                "mean_delta": mean,
                "median_delta": statistics.median(values),
                "sd_delta": sd,
                "approx_95ci_low": mean - 1.96 * sem if sem is not None else None,
                "approx_95ci_high": mean + 1.96 * sem if sem is not None else None,
                "wins": sum(value > 0 for value in values),
                "ties": sum(value == 0 for value in values),
                "losses": sum(value < 0 for value in values),
            }
        )
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_analysis(root: Path) -> dict[str, Any]:
    runs = load_runs(root)
    pairs = paired_differences(runs, "lora4") + paired_differences(runs, "lora8")
    rank_pairs = []
    lora4_lookup = {
        (row["backbone"], row["head"], row["objective"], row["seed"]): row
        for row in runs
        if row["regime"] == "lora4"
    }
    for row in runs:
        if row["regime"] != "lora8":
            continue
        key = (row["backbone"], row["head"], row["objective"], row["seed"])
        base = lora4_lookup[key]
        rank_pairs.append(
            {
                "candidate": "lora8",
                "baseline": "lora4",
                "backbone": row["backbone"],
                "head": row["head"],
                "objective": row["objective"],
                "seed": row["seed"],
                "candidate_iou": row["test_pixel_iou"],
                "baseline_iou": base["test_pixel_iou"],
                "delta_iou": row["test_pixel_iou"] - base["test_pixel_iou"],
            }
        )
    frozen_cells = grouped_summary(
        [row for row in runs if row["regime"] == "fz"],
        ("backbone", "head", "objective"),
    )
    upper_cells = grouped_summary(
        [row for row in runs if row["regime"].startswith("upperbound-")],
        ("regime", "backbone", "head"),
    )
    lora_cells = grouped_summary(
        [row for row in runs if row["regime"].startswith("lora")],
        ("regime", "backbone", "head", "objective"),
    )
    outputs = {
        "runs": runs,
        "coverage": grouped_summary(runs, ("regime",)),
        "regime_summary": grouped_summary(runs, ("regime",)),
        "regime_abmil_only": grouped_summary(
            [row for row in runs if row["head"] in {"abmil", "dpt"}], ("regime",)
        ),
        "backbone_summary": grouped_summary(runs, ("regime", "backbone")),
        "head_summary": grouped_summary(runs, ("regime", "head")),
        "objective_summary": grouped_summary(
            [row for row in runs if not row["regime"].startswith("upperbound-")],
            ("regime", "objective"),
        ),
        "objective_head_summary": grouped_summary(
            [row for row in runs if not row["regime"].startswith("upperbound-")],
            ("regime", "head", "objective"),
        ),
        "frozen_cells": frozen_cells,
        "lora_cells": lora_cells,
        "upperbound_cells": upper_cells,
        "paired_rows": pairs,
        "paired_overall": summarize_pairs(pairs, ("candidate",)),
        "paired_by_backbone": summarize_pairs(pairs, ("candidate", "backbone")),
        "paired_by_head": summarize_pairs(pairs, ("candidate", "head")),
        "paired_by_objective": summarize_pairs(pairs, ("candidate", "objective")),
        "rank8_vs_rank4_overall": summarize_pairs(rank_pairs, ("candidate", "baseline")),
        "rank8_vs_rank4_by_head": summarize_pairs(rank_pairs, ("candidate", "baseline", "head")),
        "top_frozen_cells": sorted(
            frozen_cells, key=lambda row: float(row["mean"]), reverse=True
        )[:15],
        "top_upperbound_cells": sorted(
            upper_cells, key=lambda row: float(row["mean"]), reverse=True
        )[:15],
        "top_lora_cells": sorted(
            lora_cells, key=lambda row: float(row["mean"]), reverse=True
        )[:15],
    }
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze frozen, LoRA, and dense-mask upper-bound MIL experiments.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument(
        "--package-output",
        type=Path,
        default=None,
        help="Single JSON result package path (default: <root>/experiment_results.json).",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    output_dir = args.output_dir.resolve()
    analysis = build_analysis(root)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in analysis.items():
        if isinstance(rows, list):
            _write_csv(output_dir / f"{name}.csv", rows)
    compact = {key: value for key, value in analysis.items() if key not in {"runs", "paired_rows"}}
    (output_dir / "analysis_summary.json").write_text(
        json.dumps(compact, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    package_output = (args.package_output or (root / "experiment_results.json")).resolve()
    package_output.parent.mkdir(parents=True, exist_ok=True)
    package_output.write_text(
        json.dumps(build_results_package(root, analysis), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote result package: {package_output}")
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
