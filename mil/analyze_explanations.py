from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .utils import ensure_dir, project_root


THRESHOLDS = [round(x / 10.0, 1) for x in range(1, 10)]
ENCODER_ORDER = ["eupe_vitb16", "dinov3", "tipsv2", "pe-core", "pe-lang", "clip", "siglip"]
MODEL_ORDER = ["abmil", "transmil"]
TUNING_ORDER = ["frozen", "full", "lora4", "lora8"]
PALETTE = [
    (37, 99, 235),
    (220, 38, 38),
    (5, 150, 105),
    (147, 51, 234),
    (234, 88, 12),
    (8, 145, 178),
    (190, 24, 93),
    (82, 82, 91),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate and visualize explanation artifacts.")
    parser.add_argument("--explain-dir", type=Path, default=project_root() / "explain")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-k-examples", type=int, default=6)
    return parser.parse_args()


def default_font(size: int = 14) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


FONT_SMALL = default_font(12)
FONT = default_font(14)
FONT_MEDIUM = default_font(17)
FONT_TITLE = default_font(24)


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont = FONT) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def parse_float(value: Any) -> float:
    if value is None or value == "":
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def parse_int(value: Any) -> int:
    if value is None or value == "":
        return 0
    return int(float(value))


def clean_cell(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.6f}"
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: clean_cell(row.get(key, "")) for key in fieldnames})


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def parse_run(run: str) -> dict[str, str]:
    if run.startswith("frozen_"):
        rest = run[len("frozen_") :]
        for model in MODEL_ORDER:
            suffix = f"_{model}"
            if rest.endswith(suffix):
                return {
                    "setting": "frozen",
                    "encoder": rest[: -len(suffix)],
                    "model": model,
                    "tuning": "frozen",
                    "run_group": "frozen",
                }
    if run.startswith("finetune_"):
        rest = run[len("finetune_") :]
        tuning = ""
        for candidate in ["lora8", "lora4", "full"]:
            suffix = f"_{candidate}"
            if rest.endswith(suffix):
                tuning = candidate
                rest = rest[: -len(suffix)]
                break
        for model in MODEL_ORDER:
            suffix = f"_{model}"
            if rest.endswith(suffix):
                return {
                    "setting": "finetune",
                    "encoder": rest[: -len(suffix)],
                    "model": model,
                    "tuning": tuning,
                    "run_group": "finetune",
                }
    raise ValueError(f"Cannot parse run id: {run}")


def display_name(run_info: dict[str, str]) -> str:
    model = run_info["model"].upper()
    tuning = run_info["tuning"].replace("lora", "LoRA r=") if run_info["tuning"].startswith("lora") else run_info["tuning"]
    return f"{run_info['encoder']} | {model} | {tuning}"


def resolve_path(root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return root / path


def binary_iou_np(pred: np.ndarray, mask: np.ndarray) -> float:
    pred = pred.astype(bool)
    mask = mask.astype(bool)
    union = np.logical_or(pred, mask).sum()
    if union == 0:
        return 0.0
    return float(np.logical_and(pred, mask).sum() / union)


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(ys) < 2:
        return math.nan
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def roc_auc(labels: list[int], scores: list[float]) -> float:
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    pos_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(labels: list[int], scores: list[float]) -> float:
    n_pos = sum(labels)
    if n_pos == 0:
        return math.nan
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    tp = 0
    prev_recall = 0.0
    ap = 0.0
    for rank, idx in enumerate(order, start=1):
        if labels[idx] == 1:
            tp += 1
            recall = tp / n_pos
            precision = tp / rank
            ap += (recall - prev_recall) * precision
            prev_recall = recall
    return float(ap)


def heatmap_stats(heatmap: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    heatmap = np.asarray(heatmap, dtype=np.float64)
    mask = mask.astype(bool)
    flat = np.clip(heatmap.reshape(-1), 0.0, None)
    total = float(flat.sum())
    if total > 0:
        prob = flat / total
        entropy = float(-(prob * np.log(prob + 1e-12)).sum() / math.log(len(prob)))
    else:
        entropy = math.nan
    has_mask = bool(mask.any())
    if has_mask and total > 0:
        mass = float(heatmap[mask].sum() / total)
    else:
        mass = 0.0
    if has_mask:
        peak_hit = float(mask.reshape(-1)[int(np.argmax(flat))])
        outside = ~mask
        contrast = float(heatmap[mask].mean() - heatmap[outside].mean()) if outside.any() else math.nan
    else:
        peak_hit = 0.0
        contrast = math.nan
    return {
        "mass_in_mask": mass,
        "peak_in_mask": peak_hit,
        "entropy_norm": entropy,
        "mask_contrast": contrast,
    }


def load_explanation_rows(explain_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    root = project_root()
    sample_paths = sorted(explain_dir.glob("*/*/samples.csv"))
    rows: list[dict[str, Any]] = []
    threshold_acc: dict[tuple[str, str, float], list[float]] = defaultdict(list)

    for samples_path in sample_paths:
        for raw in read_csv(samples_path):
            run_info = parse_run(raw["run"])
            npz_path = resolve_path(root, raw["heatmap_npz"])
            with np.load(npz_path) as npz:
                attention = np.asarray(npz["attention"], dtype=np.float32)
                gradcam = np.asarray(npz["gradcam"], dtype=np.float32)
                mask = np.asarray(npz["mask"], dtype=bool)

            label = parse_int(raw["label"])
            att_stats = heatmap_stats(attention, mask)
            grad_stats = heatmap_stats(gradcam, mask)
            if label == 1 and mask.any():
                for threshold in THRESHOLDS:
                    threshold_acc[(raw["run"], "attention", threshold)].append(binary_iou_np(attention >= threshold, mask))
                    threshold_acc[(raw["run"], "gradcam", threshold)].append(binary_iou_np(gradcam >= threshold, mask))

            row = {
                **run_info,
                "run": raw["run"],
                "display_name": display_name(run_info),
                "file_name": raw["file_name"],
                "label": label,
                "prob_positive": parse_float(raw["prob_positive"]),
                "pred_positive_0.50": int(parse_float(raw["prob_positive"]) >= 0.5),
                "best_threshold": parse_float(raw["best_threshold"]),
                "attention_iou_best_threshold": parse_float(raw["attention_iou_best_threshold"]),
                "gradcam_iou_best_threshold": parse_float(raw["gradcam_iou_best_threshold"]),
                "attention_mass_in_mask": att_stats["mass_in_mask"],
                "gradcam_mass_in_mask": grad_stats["mass_in_mask"],
                "attention_peak_in_mask": att_stats["peak_in_mask"],
                "gradcam_peak_in_mask": grad_stats["peak_in_mask"],
                "attention_entropy_norm": att_stats["entropy_norm"],
                "gradcam_entropy_norm": grad_stats["entropy_norm"],
                "attention_mask_contrast": att_stats["mask_contrast"],
                "gradcam_mask_contrast": grad_stats["mask_contrast"],
                "lesion_area_fraction": float(mask.mean()),
                "heatmap_npz": raw["heatmap_npz"],
                "attention_overlay": raw["attention_overlay"],
                "gradcam_overlay": raw["gradcam_overlay"],
            }
            row["attention_minus_gradcam_iou"] = row["attention_iou_best_threshold"] - row["gradcam_iou_best_threshold"]
            row["classification_error"] = int(row["pred_positive_0.50"] != label)
            rows.append(row)

    curves: list[dict[str, Any]] = []
    for (run, map_type, threshold), values in sorted(threshold_acc.items()):
        run_info = parse_run(run)
        curves.append(
            {
                **run_info,
                "run": run,
                "display_name": display_name(run_info),
                "map_type": map_type,
                "threshold": threshold,
                "positive_mean_iou": float(np.mean(values)) if values else math.nan,
                "positive_median_iou": float(np.median(values)) if values else math.nan,
                "n_positive": len(values),
            }
        )
    return rows, curves


def mean(values: list[float]) -> float:
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return math.nan
    return float(np.mean(values))


def median(values: list[float]) -> float:
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return math.nan
    return float(np.median(values))


def summarize_methods(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_run[row["run"]].append(row)

    summaries: list[dict[str, Any]] = []
    for run, run_rows in sorted(by_run.items()):
        run_info = parse_run(run)
        labels = [int(row["label"]) for row in run_rows]
        scores = [float(row["prob_positive"]) for row in run_rows]
        preds = [int(score >= 0.5) for score in scores]
        tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
        tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
        fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
        fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)
        pos_rows = [row for row in run_rows if row["label"] == 1]
        neg_rows = [row for row in run_rows if row["label"] == 0]
        tpr = tp / (tp + fn) if (tp + fn) else math.nan
        tnr = tn / (tn + fp) if (tn + fp) else math.nan
        precision = tp / (tp + fp) if (tp + fp) else math.nan
        recall = tpr
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else math.nan
        summary = {
            **run_info,
            "run": run,
            "display_name": display_name(run_info),
            "n_samples": len(run_rows),
            "n_positive": len(pos_rows),
            "n_negative": len(neg_rows),
            "accuracy_0.50": (tp + tn) / len(run_rows) if run_rows else math.nan,
            "balanced_accuracy_0.50": mean([tpr, tnr]),
            "precision_0.50": precision,
            "recall_0.50": recall,
            "f1_0.50": f1,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "auroc": roc_auc(labels, scores),
            "average_precision": average_precision(labels, scores),
            "mean_prob_positive_samples": mean([row["prob_positive"] for row in pos_rows]),
            "mean_prob_negative_samples": mean([row["prob_positive"] for row in neg_rows]),
            "probability_gap_pos_minus_neg": mean([row["prob_positive"] for row in pos_rows]) - mean([row["prob_positive"] for row in neg_rows]),
            "attention_iou_best_pos_mean": mean([row["attention_iou_best_threshold"] for row in pos_rows]),
            "attention_iou_best_pos_median": median([row["attention_iou_best_threshold"] for row in pos_rows]),
            "gradcam_iou_best_pos_mean": mean([row["gradcam_iou_best_threshold"] for row in pos_rows]),
            "gradcam_iou_best_pos_median": median([row["gradcam_iou_best_threshold"] for row in pos_rows]),
            "attention_mass_in_mask_pos_mean": mean([row["attention_mass_in_mask"] for row in pos_rows]),
            "gradcam_mass_in_mask_pos_mean": mean([row["gradcam_mass_in_mask"] for row in pos_rows]),
            "attention_peak_hit_rate_pos": mean([row["attention_peak_in_mask"] for row in pos_rows]),
            "gradcam_peak_hit_rate_pos": mean([row["gradcam_peak_in_mask"] for row in pos_rows]),
            "attention_entropy_pos_mean": mean([row["attention_entropy_norm"] for row in pos_rows]),
            "gradcam_entropy_pos_mean": mean([row["gradcam_entropy_norm"] for row in pos_rows]),
            "attention_iou_prob_corr_pos": pearson(
                [row["prob_positive"] for row in pos_rows],
                [row["attention_iou_best_threshold"] for row in pos_rows],
            ),
            "gradcam_iou_prob_corr_pos": pearson(
                [row["prob_positive"] for row in pos_rows],
                [row["gradcam_iou_best_threshold"] for row in pos_rows],
            ),
            "mean_lesion_area_fraction_pos": mean([row["lesion_area_fraction"] for row in pos_rows]),
            "best_threshold": mean([row["best_threshold"] for row in run_rows]),
        }
        summaries.append(summary)
    summaries.sort(key=lambda row: row["attention_iou_best_pos_mean"], reverse=True)
    return summaries


def summarize_samples(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_file[row["file_name"]].append(row)

    summaries: list[dict[str, Any]] = []
    for file_name, sample_rows in sorted(by_file.items()):
        label = int(sample_rows[0]["label"])
        probs = [row["prob_positive"] for row in sample_rows]
        attention = [row["attention_iou_best_threshold"] for row in sample_rows]
        gradcam = [row["gradcam_iou_best_threshold"] for row in sample_rows]
        best_attention = max(sample_rows, key=lambda row: row["attention_iou_best_threshold"])
        best_gradcam = max(sample_rows, key=lambda row: row["gradcam_iou_best_threshold"])
        vote_positive = mean([row["pred_positive_0.50"] for row in sample_rows])
        mean_attention = mean(attention)
        if label == 1:
            if mean_attention >= 0.50 and vote_positive >= 0.75:
                group = "easy_localized_positive"
            elif mean_attention >= 0.30:
                group = "partially_localized_positive"
            else:
                group = "hard_positive"
        else:
            group = "false_positive_prone_negative" if vote_positive >= 0.25 else "clean_negative"
        summaries.append(
            {
                "file_name": file_name,
                "label": label,
                "analysis_group": group,
                "n_methods": len(sample_rows),
                "lesion_area_fraction": mean([row["lesion_area_fraction"] for row in sample_rows]),
                "mean_prob_positive": mean(probs),
                "std_prob_positive": float(np.std(probs)),
                "vote_positive_rate_0.50": vote_positive,
                "mean_attention_iou_best": mean_attention,
                "median_attention_iou_best": median(attention),
                "mean_gradcam_iou_best": mean(gradcam),
                "median_gradcam_iou_best": median(gradcam),
                "methods_attention_iou_ge_0.50": sum(1 for value in attention if value >= 0.50),
                "methods_gradcam_iou_ge_0.50": sum(1 for value in gradcam if value >= 0.50),
                "best_attention_run": best_attention["run"],
                "best_attention_iou": best_attention["attention_iou_best_threshold"],
                "best_gradcam_run": best_gradcam["run"],
                "best_gradcam_iou": best_gradcam["gradcam_iou_best_threshold"],
            }
        )
    summaries.sort(key=lambda row: (row["label"], row["mean_attention_iou_best"]), reverse=True)
    return summaries


def summarize_groups(methods: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in methods:
        grouped[(row["encoder"], row["model"], row["tuning"])].append(row)
    rows = []
    for (encoder, model, tuning), values in sorted(grouped.items()):
        rows.append(
            {
                "encoder": encoder,
                "model": model,
                "tuning": tuning,
                "n_runs": len(values),
                "attention_iou_best_pos_mean": mean([row["attention_iou_best_pos_mean"] for row in values]),
                "gradcam_iou_best_pos_mean": mean([row["gradcam_iou_best_pos_mean"] for row in values]),
                "accuracy_0.50": mean([row["accuracy_0.50"] for row in values]),
                "auroc": mean([row["auroc"] for row in values]),
                "probability_gap_pos_minus_neg": mean([row["probability_gap_pos_minus_neg"] for row in values]),
                "attention_mass_in_mask_pos_mean": mean([row["attention_mass_in_mask_pos_mean"] for row in values]),
                "gradcam_mass_in_mask_pos_mean": mean([row["gradcam_mass_in_mask_pos_mean"] for row in values]),
            }
        )
    return rows


def value_color(value: float, max_value: float = 0.65) -> tuple[int, int, int]:
    if math.isnan(value):
        return (230, 230, 230)
    t = max(0.0, min(1.0, value / max_value))
    low = np.array([246, 247, 250])
    high = np.array([16, 120, 107])
    color = low * (1.0 - t) + high * t
    return tuple(int(x) for x in color)


def draw_hbar_grouped(
    rows: list[dict[str, Any]],
    keys: list[str],
    labels: list[str],
    colors: list[tuple[int, int, int]],
    title: str,
    out_path: Path,
    max_value: float = 1.0,
) -> None:
    row_h = 30
    width = 1700
    left = 450
    right = 90
    top = 86
    bottom = 70
    height = top + len(rows) * row_h + bottom
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 22), title, fill=(20, 20, 20), font=FONT_TITLE)
    chart_w = width - left - right
    for tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        x = left + int(chart_w * tick)
        draw.line((x, top - 12, x, height - bottom + 8), fill=(226, 232, 240), width=1)
        draw.text((x - 14, height - bottom + 18), f"{tick:.2f}", fill=(85, 85, 85), font=FONT_SMALL)
    legend_x = left
    for label, color in zip(labels, colors):
        draw.rectangle((legend_x, 35, legend_x + 18, 50), fill=color)
        draw.text((legend_x + 24, 32), label, fill=(40, 40, 40), font=FONT)
        legend_x += 210
    for idx, row in enumerate(rows):
        y = top + idx * row_h
        if idx % 2 == 0:
            draw.rectangle((0, y - 3, width, y + row_h - 3), fill=(248, 250, 252))
        draw.text((24, y + 3), str(row["display_name"]), fill=(25, 25, 25), font=FONT_SMALL)
        bar_h = 9
        gap = 3
        for j, (key, color) in enumerate(zip(keys, colors)):
            value = row.get(key, math.nan)
            if math.isnan(value):
                continue
            bar_y = y + 2 + j * (bar_h + gap)
            bar_w = int(chart_w * max(0.0, min(max_value, value)) / max_value)
            draw.rectangle((left, bar_y, left + bar_w, bar_y + bar_h), fill=color)
            draw.text((left + bar_w + 6, bar_y - 2), f"{value:.3f}", fill=(45, 45, 45), font=FONT_SMALL)
    img.save(out_path)


def draw_heatmap_matrix(methods: list[dict[str, Any]], out_path: Path) -> None:
    value_map = {(row["encoder"], row["model"], row["tuning"]): row["attention_iou_best_pos_mean"] for row in methods}
    encoders = [encoder for encoder in ENCODER_ORDER if any(row["encoder"] == encoder for row in methods)]
    columns = [(model, tuning) for model in MODEL_ORDER for tuning in TUNING_ORDER]
    cell_w = 140
    cell_h = 52
    left = 180
    top = 105
    width = left + len(columns) * cell_w + 50
    height = top + len(encoders) * cell_h + 80
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 24), "Positive-sample attention IoU by encoder, head, and tuning", fill=(20, 20, 20), font=FONT_TITLE)
    for col_idx, (model, tuning) in enumerate(columns):
        x = left + col_idx * cell_w
        label = f"{model.upper()}\n{tuning}"
        parts = label.split("\n")
        draw.text((x + 8, 65), parts[0], fill=(45, 45, 45), font=FONT_SMALL)
        draw.text((x + 8, 82), parts[1], fill=(85, 85, 85), font=FONT_SMALL)
    for row_idx, encoder in enumerate(encoders):
        y = top + row_idx * cell_h
        draw.text((24, y + 17), encoder, fill=(25, 25, 25), font=FONT)
        for col_idx, key in enumerate(columns):
            x = left + col_idx * cell_w
            value = value_map.get((encoder, key[0], key[1]), math.nan)
            color = value_color(value)
            draw.rectangle((x, y, x + cell_w - 4, y + cell_h - 4), fill=color, outline=(226, 232, 240))
            label = "NA" if math.isnan(value) else f"{value:.3f}"
            tw, th = text_size(draw, label, FONT)
            draw.text((x + (cell_w - tw) / 2 - 2, y + (cell_h - th) / 2 - 4), label, fill=(20, 20, 20), font=FONT)
    img.save(out_path)


def draw_line_chart(curves: list[dict[str, Any]], methods: list[dict[str, Any]], map_type: str, out_path: Path) -> None:
    metric_key = "attention_iou_best_pos_mean" if map_type == "attention" else "gradcam_iou_best_pos_mean"
    top_runs = [row["run"] for row in sorted(methods, key=lambda row: row[metric_key], reverse=True)[:8]]
    curve_map: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for row in curves:
        if row["map_type"] == map_type and row["run"] in top_runs:
            curve_map[row["run"]].append((row["threshold"], row["positive_mean_iou"]))
    width = 1500
    height = 850
    left = 90
    top = 80
    chart_w = 980
    chart_h = 650
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title = f"{map_type.title()} threshold sensitivity on positive test samples"
    draw.text((24, 24), title, fill=(20, 20, 20), font=FONT_TITLE)
    draw.line((left, top + chart_h, left + chart_w, top + chart_h), fill=(30, 30, 30), width=2)
    draw.line((left, top, left, top + chart_h), fill=(30, 30, 30), width=2)
    for tick in [0.0, 0.2, 0.4, 0.6, 0.8]:
        y = top + chart_h - int(chart_h * tick / 0.8)
        draw.line((left - 4, y, left + chart_w, y), fill=(226, 232, 240), width=1)
        draw.text((24, y - 8), f"{tick:.1f}", fill=(85, 85, 85), font=FONT_SMALL)
    for threshold in THRESHOLDS:
        x = left + int(chart_w * (threshold - 0.1) / 0.8)
        draw.line((x, top + chart_h, x, top + chart_h + 5), fill=(30, 30, 30), width=1)
        draw.text((x - 10, top + chart_h + 12), f"{threshold:.1f}", fill=(85, 85, 85), font=FONT_SMALL)
    for idx, run in enumerate(top_runs):
        points = sorted(curve_map.get(run, []))
        if len(points) < 2:
            continue
        color = PALETTE[idx % len(PALETTE)]
        xy = []
        for threshold, value in points:
            x = left + int(chart_w * (threshold - 0.1) / 0.8)
            y = top + chart_h - int(chart_h * min(0.8, value) / 0.8)
            xy.append((x, y))
        draw.line(xy, fill=color, width=3)
        for x, y in xy:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        label = next(row["display_name"] for row in methods if row["run"] == run)
        legend_y = top + idx * 48
        draw.rectangle((1120, legend_y + 4, 1140, legend_y + 20), fill=color)
        draw.text((1150, legend_y), label, fill=(35, 35, 35), font=FONT_SMALL)
    draw.text((left + chart_w // 2 - 40, height - 48), "Threshold", fill=(45, 45, 45), font=FONT)
    draw.text((22, top - 30), "Mean IoU", fill=(45, 45, 45), font=FONT)
    img.save(out_path)


def draw_scatter(rows: list[dict[str, Any]], out_path: Path) -> None:
    pos_rows = [row for row in rows if row["label"] == 1]
    width = 1200
    height = 900
    left = 90
    top = 80
    chart_w = 980
    chart_h = 680
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 24), "Model confidence vs attention localization", fill=(20, 20, 20), font=FONT_TITLE)
    draw.line((left, top + chart_h, left + chart_w, top + chart_h), fill=(30, 30, 30), width=2)
    draw.line((left, top, left, top + chart_h), fill=(30, 30, 30), width=2)
    for tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        x = left + int(chart_w * tick)
        y = top + chart_h - int(chart_h * tick)
        draw.line((x, top, x, top + chart_h + 4), fill=(226, 232, 240), width=1)
        draw.line((left - 4, y, left + chart_w, y), fill=(226, 232, 240), width=1)
        draw.text((x - 12, top + chart_h + 12), f"{tick:.2f}", fill=(85, 85, 85), font=FONT_SMALL)
        draw.text((35, y - 8), f"{tick:.2f}", fill=(85, 85, 85), font=FONT_SMALL)
    colors = {"frozen": (37, 99, 235), "finetune": (234, 88, 12)}
    for row in pos_rows:
        x = left + int(chart_w * max(0.0, min(1.0, row["prob_positive"])))
        y = top + chart_h - int(chart_h * max(0.0, min(1.0, row["attention_iou_best_threshold"])))
        color = colors[row["setting"]]
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
    draw.rectangle((820, 110, 838, 126), fill=colors["frozen"])
    draw.text((848, 106), "Frozen head", fill=(35, 35, 35), font=FONT)
    draw.rectangle((820, 140, 838, 156), fill=colors["finetune"])
    draw.text((848, 136), "Full/LoRA", fill=(35, 35, 35), font=FONT)
    draw.text((left + chart_w // 2 - 80, height - 64), "Predicted positive probability", fill=(45, 45, 45), font=FONT)
    draw.text((20, top - 28), "Attention IoU", fill=(45, 45, 45), font=FONT)
    img.save(out_path)


def draw_sample_bars(samples: list[dict[str, Any]], out_path: Path) -> None:
    hard = [row for row in samples if row["label"] == 1]
    hard = sorted(hard, key=lambda row: row["mean_attention_iou_best"])[:20]
    rows = [{"display_name": row["file_name"], "value": row["mean_attention_iou_best"]} for row in hard]
    row_h = 30
    width = 1500
    left = 470
    right = 80
    top = 80
    bottom = 70
    height = top + len(rows) * row_h + bottom
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 24), "Hardest positive samples by mean attention IoU across methods", fill=(20, 20, 20), font=FONT_TITLE)
    chart_w = width - left - right
    for tick in [0.0, 0.25, 0.50, 0.75, 1.0]:
        x = left + int(chart_w * tick)
        draw.line((x, top - 10, x, height - bottom + 8), fill=(226, 232, 240), width=1)
        draw.text((x - 14, height - bottom + 18), f"{tick:.2f}", fill=(85, 85, 85), font=FONT_SMALL)
    for idx, row in enumerate(rows):
        y = top + idx * row_h
        if idx % 2 == 0:
            draw.rectangle((0, y - 3, width, y + row_h - 3), fill=(248, 250, 252))
        draw.text((24, y + 4), row["display_name"], fill=(25, 25, 25), font=FONT_SMALL)
        bar_w = int(chart_w * row["value"])
        draw.rectangle((left, y + 5, left + bar_w, y + 18), fill=(220, 38, 38))
        draw.text((left + bar_w + 6, y + 2), f"{row['value']:.3f}", fill=(45, 45, 45), font=FONT_SMALL)
    img.save(out_path)


def mask_edges(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    edges = np.zeros_like(mask, dtype=bool)
    edges[:-1, :] |= mask[:-1, :] != mask[1:, :]
    edges[1:, :] |= mask[:-1, :] != mask[1:, :]
    edges[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    edges[:, 1:] |= mask[:, :-1] != mask[:, 1:]
    return edges


def add_gt_outline(overlay: Image.Image, mask: np.ndarray, color: tuple[int, int, int] = (255, 0, 0), width: int = 2) -> Image.Image:
    mask_img = Image.fromarray(mask.astype(np.uint8) * 255).resize(overlay.size, Image.Resampling.NEAREST)
    edges = mask_edges(np.asarray(mask_img) > 0)
    out = np.asarray(overlay).copy()
    outline = edges.copy()
    for offset in range(1, width):
        outline[:-offset, :] |= edges[offset:, :]
        outline[offset:, :] |= edges[:-offset, :]
        outline[:, :-offset] |= edges[:, offset:]
        outline[:, offset:] |= edges[:, :-offset]
    out[outline] = np.array(color, dtype=np.uint8)
    return Image.fromarray(out)


def make_contact_sheet(run_rows: list[dict[str, Any]], title: str, out_path: Path, top_k: int, hardest: bool) -> None:
    root = project_root()
    pos_rows = [row for row in run_rows if row["label"] == 1]
    selected = sorted(pos_rows, key=lambda row: row["attention_iou_best_threshold"], reverse=not hardest)[:top_k]
    thumb = 224
    left = 430
    col_gap = 24
    row_h = thumb + 46
    width = left + 2 * thumb + col_gap + 60
    height = 82 + len(selected) * row_h + 30
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 24), title, fill=(20, 20, 20), font=FONT_TITLE)
    draw.text((left, 58), "Attention", fill=(45, 45, 45), font=FONT)
    draw.text((left + thumb + col_gap, 58), "Grad-CAM", fill=(45, 45, 45), font=FONT)
    for idx, row in enumerate(selected):
        y = 86 + idx * row_h
        draw.text((24, y + 12), row["file_name"], fill=(25, 25, 25), font=FONT_SMALL)
        draw.text(
            (24, y + 34),
            f"prob={row['prob_positive']:.3f}  att_iou={row['attention_iou_best_threshold']:.3f}  grad_iou={row['gradcam_iou_best_threshold']:.3f}",
            fill=(65, 65, 65),
            font=FONT_SMALL,
        )
        with np.load(resolve_path(root, row["heatmap_npz"])) as npz:
            mask = np.asarray(npz["mask"], dtype=bool)
        for col, key in enumerate(["attention_overlay", "gradcam_overlay"]):
            path = resolve_path(root, row[key])
            overlay = Image.open(path).convert("RGB").resize((thumb, thumb), Image.Resampling.BILINEAR)
            overlay = add_gt_outline(overlay, mask)
            x = left + col * (thumb + col_gap)
            img.paste(overlay, (x, y))
            draw.rectangle((x, y, x + thumb, y + thumb), outline=(203, 213, 225), width=1)
    img.save(out_path)


def write_markdown(out_path: Path, methods: list[dict[str, Any]], samples: list[dict[str, Any]], figures: list[str]) -> None:
    def md_cell(value: Any) -> str:
        return str(value).replace("|", "\\|")

    top_methods = methods[:10]
    hard_pos = sorted([row for row in samples if row["label"] == 1], key=lambda row: row["mean_attention_iou_best"])[:10]
    false_pos = sorted(
        [row for row in samples if row["label"] == 0],
        key=lambda row: row["vote_positive_rate_0.50"],
        reverse=True,
    )[:10]
    lines = [
        "# Explanation Analysis",
        "",
        "This directory aggregates the per-method explanation artifacts from `explain/` into analysis-ready tables and figures.",
        "",
        "## Tables",
        "",
        "- `all_samples.csv`: one row per method and test tile, with probabilities, IoU, attribution mass, peak-hit, entropy, and mask-area diagnostics.",
        "- `method_summary.csv`: one row per method, with classification metrics and positive-sample localization metrics.",
        "- `sample_difficulty.csv`: one row per test tile, aggregating agreement and localization quality across all methods.",
        "- `threshold_curves.csv`: positive-sample IoU curves from threshold 0.10 to 0.90 for attention and Grad-CAM maps.",
        "- `encoder_model_summary.csv`: compact grouped summary by encoder, MIL head, and tuning mode.",
        "",
        "## Figures",
        "",
    ]
    lines += [f"- `{name}`" for name in figures]
    lines += [
        "",
        "Contact-sheet overlays draw the ground-truth lesion-mask boundary in red.",
        "",
        "## Top Methods By Attention IoU On Positive Samples",
        "",
        "| Rank | Method | Attention IoU | Grad-CAM IoU | Acc@0.50 | AUROC |",
        "| ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for idx, row in enumerate(top_methods, start=1):
        lines.append(
            f"| {idx} | {md_cell(row['display_name'])} | {row['attention_iou_best_pos_mean']:.3f} | "
            f"{row['gradcam_iou_best_pos_mean']:.3f} | {row['accuracy_0.50']:.3f} | {row['auroc']:.3f} |"
        )
    lines += [
        "",
        "## Hard Positive Samples",
        "",
        "| Tile | Mean Attention IoU | Mean Grad-CAM IoU | Positive Vote Rate | Best Attention Run |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for row in hard_pos:
        lines.append(
            f"| {md_cell(row['file_name'])} | {row['mean_attention_iou_best']:.3f} | "
            f"{row['mean_gradcam_iou_best']:.3f} | {row['vote_positive_rate_0.50']:.3f} | {md_cell(row['best_attention_run'])} |"
        )
    lines += [
        "",
        "## False-Positive-Prone Negative Samples",
        "",
        "| Tile | Positive Vote Rate | Mean Positive Probability | Best Attention Run |",
        "| --- | ---: | ---: | --- |",
    ]
    for row in false_pos:
        lines.append(
            f"| {md_cell(row['file_name'])} | {row['vote_positive_rate_0.50']:.3f} | "
            f"{row['mean_prob_positive']:.3f} | {md_cell(row['best_attention_run'])} |"
        )
    lines += [
        "",
        "Interpretation note: attention maps come from the MIL head, while Grad-CAM maps come from token gradients. Both are normalized per tile, so cross-method comparisons should focus on IoU, mass-in-mask, peak-hit rate, and threshold curves rather than raw heatmap intensity.",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    explain_dir = args.explain_dir
    out_dir = ensure_dir(args.output_dir or explain_dir / "analysis")
    rows, curves = load_explanation_rows(explain_dir)
    methods = summarize_methods(rows)
    samples = summarize_samples(rows)
    groups = summarize_groups(methods)

    all_sample_fields = [
        "setting",
        "encoder",
        "model",
        "tuning",
        "run",
        "display_name",
        "file_name",
        "label",
        "prob_positive",
        "pred_positive_0.50",
        "classification_error",
        "best_threshold",
        "attention_iou_best_threshold",
        "gradcam_iou_best_threshold",
        "attention_minus_gradcam_iou",
        "attention_mass_in_mask",
        "gradcam_mass_in_mask",
        "attention_peak_in_mask",
        "gradcam_peak_in_mask",
        "attention_entropy_norm",
        "gradcam_entropy_norm",
        "attention_mask_contrast",
        "gradcam_mask_contrast",
        "lesion_area_fraction",
        "heatmap_npz",
        "attention_overlay",
        "gradcam_overlay",
    ]
    write_csv(out_dir / "all_samples.csv", rows, all_sample_fields)
    write_csv(out_dir / "method_summary.csv", methods)
    write_csv(out_dir / "sample_difficulty.csv", samples)
    write_csv(out_dir / "threshold_curves.csv", curves)
    write_csv(out_dir / "encoder_model_summary.csv", groups)

    figures = [
        "method_localization_bars.png",
        "encoder_tuning_heatmap.png",
        "attention_threshold_curves.png",
        "gradcam_threshold_curves.png",
        "confidence_vs_attention_iou.png",
        "hard_positive_samples.png",
        "top_method_best_cases.png",
        "top_method_hard_cases.png",
    ]
    draw_hbar_grouped(
        methods,
        ["attention_iou_best_pos_mean", "gradcam_iou_best_pos_mean"],
        ["Attention IoU", "Grad-CAM IoU"],
        [(37, 99, 235), (220, 38, 38)],
        "Positive-sample localization IoU by method",
        out_dir / figures[0],
    )
    draw_heatmap_matrix(methods, out_dir / figures[1])
    draw_line_chart(curves, methods, "attention", out_dir / figures[2])
    draw_line_chart(curves, methods, "gradcam", out_dir / figures[3])
    draw_scatter(rows, out_dir / figures[4])
    draw_sample_bars(samples, out_dir / figures[5])
    best_run = methods[0]["run"]
    best_rows = [row for row in rows if row["run"] == best_run]
    make_contact_sheet(
        best_rows,
        f"Best localized positive cases: {methods[0]['display_name']}",
        out_dir / figures[6],
        args.top_k_examples,
        hardest=False,
    )
    make_contact_sheet(
        best_rows,
        f"Hard positive cases for top method: {methods[0]['display_name']}",
        out_dir / figures[7],
        args.top_k_examples,
        hardest=True,
    )

    write_markdown(out_dir / "README.md", methods, samples, figures)
    with (out_dir / "analysis_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "n_methods": len(methods),
                "n_method_sample_rows": len(rows),
                "n_test_samples": len(samples),
                "figures": figures,
                "tables": [
                    "all_samples.csv",
                    "method_summary.csv",
                    "sample_difficulty.csv",
                    "threshold_curves.csv",
                    "encoder_model_summary.csv",
                ],
                "top_method_by_attention_iou": methods[0]["run"] if methods else None,
            },
            f,
            indent=2,
        )
    print(f"wrote {out_dir}")
    print(f"methods={len(methods)} rows={len(rows)} samples={len(samples)}")
    if methods:
        print(f"top_attention_method={methods[0]['run']} iou={methods[0]['attention_iou_best_pos_mean']:.4f}")


if __name__ == "__main__":
    main()
