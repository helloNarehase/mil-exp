from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare TIPSv2 supervised, weak full-tuning, and no-backbone-fine-tuning segmentation IoU."
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--model", default="abmil", choices=["abmil", "transmil"])
    parser.add_argument("--objective", default="none", choices=["none", "nce", "nce_balanced", "lejepa", "nce_direct", "lejepa_direct"])
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_metrics(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    return [(path, json.loads(path.read_text(encoding="utf-8"))) for path in sorted(paths)]


def select_objective(
    records: list[tuple[Path, dict[str, Any]]], objective: str
) -> list[tuple[Path, dict[str, Any]]]:
    selected: dict[int, tuple[Path, dict[str, Any]]] = {}
    for path, metrics in records:
        if metrics.get("objective", "none") == objective:
            selected[int(metrics["seed"])] = (path, metrics)
    return [selected[seed] for seed in sorted(selected)]


def validation_selected_pixel_iou(metrics: dict[str, Any]) -> tuple[float, float]:
    threshold = float(metrics["best_val"]["best_pix_threshold"])
    key = f"pix_iou_pos@{threshold:.2f}"
    return threshold, float(metrics["test"][key])


def summarize(name: str, records: list[tuple[Path, dict[str, Any]]], source: str) -> dict[str, Any]:
    values = []
    runs = []
    for path, metrics in records:
        threshold, iou = validation_selected_pixel_iou(metrics)
        values.append(iou)
        runs.append({"seed": int(metrics["seed"]), "threshold": threshold, "test_pixel_iou": iou, "path": str(path)})
    if not values:
        return {"condition": name, "source": source, "n": 0, "runs": []}
    return {
        "condition": name,
        "source": source,
        "n": len(values),
        "mean_test_pixel_iou": statistics.fmean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "min_test_pixel_iou": min(values),
        "max_test_pixel_iou": max(values),
        "runs": runs,
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    supervised = load_metrics(list(root.glob("outputs_upperbound/runs/tipsv2_dpt_seed*/metrics.json")))
    weak_full = select_objective(
        load_metrics(list(root.glob(f"outputs_finetune/runs/tipsv2_{args.model}_full*_seed*/metrics.json"))),
        args.objective,
    )
    frozen_aligned = select_objective(
        load_metrics(list(root.glob(f"outputs_finetune/runs/tipsv2_{args.model}_frozen*_seed*/metrics.json"))),
        args.objective,
    )
    if frozen_aligned:
        frozen = frozen_aligned
        frozen_source = "outputs_finetune (same online-image runner as full)"
    else:
        legacy_suffix = f"_{args.objective}" if args.objective != "none" else "_none"
        frozen = load_metrics(
            list(root.glob(f"outputs/runs/tipsv2_{args.model}{legacy_suffix}_seed*/metrics.json"))
        )
        frozen_source = "outputs (legacy cached-feature frozen baseline; not strictly matched)"

    summaries = [
        summarize("fully_supervised_dense_mask", supervised, "outputs_upperbound"),
        summarize("weak_mil_full_backbone_tuning", weak_full, "outputs_finetune"),
        summarize("weak_mil_no_backbone_fine_tuning", frozen, frozen_source),
    ]
    available_means = [item.get("mean_test_pixel_iou") for item in summaries]
    expected_order_observed = (
        all(value is not None for value in available_means)
        and available_means[0] > available_means[1] > available_means[2]
    )
    report = {
        "metric": "positive-sample test pixel IoU at the validation-selected threshold",
        "encoder": "tipsv2",
        "model": args.model,
        "objective": args.objective,
        "expected_order": [
            "fully_supervised_dense_mask",
            "weak_mil_full_backbone_tuning",
            "weak_mil_no_backbone_fine_tuning",
        ],
        "expected_order_observed": expected_order_observed,
        "conditions": summaries,
        "comparability_warning": (
            "Seed counts and training implementations must match before treating this as a controlled statistical comparison."
        ),
    }
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
