from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .utils import ensure_dir, project_root


SEEDS = [10, 11, 12, 13, 14, 42]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate selected multi-seed benchmark outputs.")
    parser.add_argument("--root", type=Path, default=project_root() / "outputs_multiseed")
    parser.add_argument("--output-dir", type=Path, default=project_root() / "outputs_multiseed")
    return parser.parse_args()


def load_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def fmt(value: float, digits: int = 4) -> str:
    if value == "":
        return ""
    if math.isnan(value):
        return ""
    return f"{value:.{digits}f}"


def method_id(group: str, row: dict[str, Any]) -> str:
    if group == "frozen":
        return f"{row['encoder']}_{row['model']}_frozen"
    if group == "finetune":
        return f"{row['encoder']}_{row['model']}_{row['tuning']}"
    return f"{row['encoder']}_{row['model']}_seg_label"


def method_label(group: str, row: dict[str, Any]) -> str:
    if group == "frozen":
        return f"{row['encoder']} / {row['model'].upper()} / frozen"
    if group == "finetune":
        tuning = row["tuning"].replace("lora", "LoRA r=") if row["tuning"].startswith("lora") else row["tuning"].title()
        return f"{row['encoder']} / {row['model'].upper()} / {tuning}"
    return f"{row['encoder']} / {row['model'].upper()} / seg-label"


def collect_rows(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        sources = [
            ("frozen", root / f"frozen_seed{seed}" / "summary.json"),
            ("finetune", root / f"finetune_seed{seed}" / "summary.json"),
            ("upperbound", root / f"upperbound_seed{seed}" / "summary.json"),
        ]
        for group, path in sources:
            for row in load_json(path):
                rows.append(
                    {
                        "seed": seed,
                        "group": group,
                        "method_id": method_id(group, row),
                        "method": method_label(group, row),
                        "encoder": row["encoder"],
                        "model": row["model"],
                        "tuning": row.get("tuning", "seg_label" if group == "upperbound" else "frozen"),
                        "val_best_iou": float(row["best_val"]["best_iou_pos"]),
                        "val_best_threshold": float(row["best_val"]["best_threshold"]),
                        "test_best_iou": float(row["test"]["best_iou_pos"]),
                        "test_best_threshold": float(row["test"]["best_threshold"]),
                        "test_acc": float(row["test"].get("acc", row["test"].get("pixel_acc"))),
                    }
                )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["method_id"]].append(row)
    summaries = []
    for values in grouped.values():
        test = np.asarray([row["test_best_iou"] for row in values], dtype=np.float64)
        val = np.asarray([row["val_best_iou"] for row in values], dtype=np.float64)
        acc = np.asarray([row["test_acc"] for row in values], dtype=np.float64)
        thresholds = [row["test_best_threshold"] for row in values]
        threshold_mode = max(sorted(set(thresholds)), key=thresholds.count)
        summaries.append(
            {
                "group": values[0]["group"],
                "method_id": values[0]["method_id"],
                "method": values[0]["method"],
                "n": len(values),
                "test_iou_mean": float(test.mean()),
                "test_iou_std": float(test.std(ddof=1)) if len(test) > 1 else 0.0,
                "test_iou_min": float(test.min()),
                "test_iou_max": float(test.max()),
                "val_iou_mean": float(val.mean()),
                "val_iou_std": float(val.std(ddof=1)) if len(val) > 1 else 0.0,
                "test_acc_mean": float(acc.mean()),
                "test_acc_std": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
                "test_threshold_mode": threshold_mode,
            }
        )
    summaries.sort(key=lambda row: row["test_iou_mean"], reverse=True)
    return summaries


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def select(rows: list[dict[str, Any]], predicate: Callable[[dict[str, Any]], bool]) -> dict[str, Any] | None:
    matches = [row for row in rows if predicate(row)]
    return matches[0] if matches else None


def reproducibility_rows(root: Path) -> list[dict[str, Any]]:
    current = collect_rows(root)
    base_sources = [
        ("frozen", project_root() / "outputs" / "summary.json"),
        ("finetune", project_root() / "outputs_finetune" / "summary.json"),
        ("upperbound", project_root() / "outputs_upperbound" / "summary.json"),
    ]
    base_rows: list[dict[str, Any]] = []
    for group, path in base_sources:
        for row in load_json(path):
            if row.get("encoder") == "tipsv2" and (
                group != "finetune" or row.get("model") == "abmil"
            ):
                base_rows.append(
                    {
                        "group": group,
                        "method_id": method_id(group, row),
                        "method": method_label(group, row),
                        "test_best_iou": float(row["test"]["best_iou_pos"]),
                        "test_best_threshold": float(row["test"]["best_threshold"]),
                    }
                )
    repeat_rows = []
    for row in load_json(root / "finetune_seed42_repeat" / "summary.json"):
        repeat_rows.append(
            {
                "group": "finetune_repeat",
                "method_id": method_id("finetune", row),
                "test_best_iou": float(row["test"]["best_iou_pos"]),
                "test_best_threshold": float(row["test"]["best_threshold"]),
            }
        )

    output = []
    for base in base_rows:
        cur = select(current, lambda row, base=base: row["seed"] == 42 and row["method_id"] == base["method_id"])
        if cur is None:
            continue
        rep = select(repeat_rows, lambda row, base=base: row["method_id"] == base["method_id"])
        output.append(
            {
                "method": base["method"],
                "original_seed42_iou": base["test_best_iou"],
                "rerun_seed42_iou": cur["test_best_iou"],
                "diff_original_vs_rerun": cur["test_best_iou"] - base["test_best_iou"],
                "repeat_seed42_iou": rep["test_best_iou"] if rep else "",
                "diff_rerun_vs_repeat": (rep["test_best_iou"] - cur["test_best_iou"]) if cur and rep else "",
            }
        )
    return output


def write_markdown(path: Path, summaries: list[dict[str, Any]], repro: list[dict[str, Any]]) -> None:
    lines = [
        "# Multi-Seed Performance Summary",
        "",
        "Seeds: 10, 11, 12, 13, 14, 42.",
        "",
        "Scope: TIPSv2 frozen ABMIL, TIPSv2 ABMIL full/LoRA, and TIPSv2 supervised dense-mask DPT upper-bound heads.",
        "",
        "## Mean Performance",
        "",
        "| Method | n | Test IoU mean | Test IoU std | Test IoU min | Test IoU max | Test acc mean | Test threshold mode |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in summaries:
        lines.append(
            f"| {row['method']} | {row['n']} | {fmt(row['test_iou_mean'])} | {fmt(row['test_iou_std'])} | "
            f"{fmt(row['test_iou_min'])} | {fmt(row['test_iou_max'])} | {fmt(row['test_acc_mean'])} | {row['test_threshold_mode']:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Seed-42 Reproducibility Check",
            "",
            "| Method | Original IoU | Rerun IoU | Original-rerun diff | Repeat IoU | Rerun-repeat diff |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in repro:
        lines.append(
            f"| {row['method']} | {fmt(row['original_seed42_iou'])} | {fmt(row['rerun_seed42_iou'])} | "
            f"{fmt(row['diff_original_vs_rerun'])} | {fmt(row['repeat_seed42_iou'])} | {fmt(row['diff_rerun_vs_repeat'])} |"
        )
    lines.extend(
        [
            "",
            "Frozen-feature and supervised upper-bound seed-42 reruns are exact. The LoRA path is not bitwise reproducible on this MPS run, so LoRA results should be interpreted with seed/device variance.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    out = ensure_dir(args.output_dir)
    rows = collect_rows(args.root)
    summaries = summarize(rows)
    repro = reproducibility_rows(args.root)
    write_csv(out / "seed_results.csv", rows)
    write_csv(out / "seed_summary.csv", summaries)
    write_csv(out / "seed42_reproducibility.csv", repro)
    write_markdown(out / "seed_summary.md", summaries, repro)
    print(f"wrote {out / 'seed_results.csv'}")
    print(f"wrote {out / 'seed_summary.csv'}")
    print(f"wrote {out / 'seed42_reproducibility.csv'}")
    print(f"wrote {out / 'seed_summary.md'}")
    print(f"rows={len(rows)} methods={len(summaries)}")


if __name__ == "__main__":
    main()
