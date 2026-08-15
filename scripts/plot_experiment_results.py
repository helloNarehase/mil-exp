from __future__ import annotations

import csv
import os
import textwrap
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(FIG_DIR / ".mplconfig"))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


REPORT_TEST = ROOT / "outputs_auc_eval" / "run_results.csv"
SEED_SUMMARY = ROOT / "outputs_auc_eval" / "aggregated_results.csv"

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}

BLUE = {"xlight": "#EAF1FE", "light": "#CEDFFE", "base": "#A3BEFA", "mid": "#5477C4", "dark": "#2E4780"}
ORANGE = {"xlight": "#FFEDDE", "light": "#FFBDA1", "base": "#F0986E", "mid": "#CC6F47", "dark": "#804126"}
OLIVE = {"xlight": "#D8ECBD", "light": "#BEEB96", "base": "#A3D576", "mid": "#71B436", "dark": "#386411"}
GOLD = {"xlight": "#FFF4C2", "light": "#FFEA8F", "base": "#FFE15B", "mid": "#B8A037", "dark": "#736422"}
NEUTRAL = {"xlight": "#F4F5F7", "light": "#E2E5EA", "base": "#C5CAD3", "mid": "#7A828F", "dark": "#464C55"}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.edgecolor": TOKENS["axis"],
            "axes.labelcolor": TOKENS["muted"],
            "axes.titlecolor": TOKENS["ink"],
            "xtick.color": TOKENS["muted"],
            "ytick.color": TOKENS["ink"],
            "font.family": ["DejaVu Sans", "Arial", "sans-serif"],
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": TOKENS["grid"],
            "grid.linewidth": 0.8,
            "grid.alpha": 1.0,
        }
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def method_label(row: dict[str, str], *, include_group: bool = True) -> str:
    model = {
        "abmil": "ABMIL",
        "transmil": "TransMIL",
        "patchseg": "PatchSeg",
        "dpt": "DPT",
    }.get(row["model"], row["model"])
    tuning = {
        "lora8": "LoRA8",
        "lora4": "LoRA4",
        "full": "Full",
        "frozen": "Frozen",
        "seg_label": "seg",
        "none": "BCE",
        "nce": "InfoNCE",
        "nce_balanced": "InfoNCE Balanced",
        "nce_direct": "InfoNCE Direct",
        "lejepa": "LeJEPA",
        "lejepa_direct": "LeJEPA Direct",
    }.get(row["tuning"], row["tuning"])
    label = f"{row['encoder']} / {model} / {tuning}"
    if not include_group:
        return label
    group = {
        "upperbound": "UB",
        "finetune": "FT",
        "augmented": "AUG",
        "frozen": "FZ",
    }.get(row["group"], row["group"])
    return f"{group} | {label}"


def wrap_labels(labels: list[str], width: int = 36) -> list[str]:
    return [textwrap.fill(label, width=width, break_long_words=False) for label in labels]


def add_header(fig: plt.Figure, ax: plt.Axes, title: str, subtitle: str) -> None:
    fig.subplots_adjust(top=0.80)
    left = ax.get_position().x0
    fig.text(left, 0.94, title, ha="left", va="top", fontsize=17, fontweight="bold", color=TOKENS["ink"])
    fig.text(
        left,
        0.895,
        textwrap.fill(subtitle, width=128, break_long_words=False),
        ha="left",
        va="top",
        fontsize=10.5,
        color=TOKENS["muted"],
        linespacing=1.25,
    )


def finish_bar_axis(ax: plt.Axes, xlabel: str = "Pixel-mask IoU") -> None:
    ax.set_xlabel(xlabel, labelpad=10)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.spines["left"].set_color(TOKENS["axis"])
    ax.spines["bottom"].set_color(TOKENS["axis"])


def save(fig: plt.Figure, stem: str) -> None:
    png = FIG_DIR / f"{stem}.png"
    svg = FIG_DIR / f"{stem}.svg"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    fig.savefig(svg, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(png.relative_to(ROOT))
    print(svg.relative_to(ROOT))


def color_for_row(row: dict[str, str]) -> str:
    if row["group"] == "upperbound":
        return ORANGE["mid"] if row["model"] == "dpt" else ORANGE["base"]
    if row["tuning"] == "nce":
        return OLIVE["mid"]
    if row["tuning"] == "none":
        return BLUE["mid"]
    if row["tuning"] == "lejepa":
        return GOLD["base"]
    return NEUTRAL["base"]


def plot_top_seed42(rows: list[dict[str, str]]) -> None:
    # Filter for seed 42
    rows_seed42 = [r for r in rows if r["seed"] == "42"]
    ranked = sorted(rows_seed42, key=lambda r: f(r, "test_loc_val_selected_iou_pos"), reverse=True)[:24]
    labels = [method_label(r) for r in ranked]
    values = [f(r, "test_loc_val_selected_iou_pos") for r in ranked]
    colors = [color_for_row(r) for r in ranked]

    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    y = list(range(len(ranked)))
    ax.barh(y, values, color=colors, edgecolor=TOKENS["panel"], linewidth=0.8)
    ax.set_yticks(y, wrap_labels(labels, 34))
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.62)
    finish_bar_axis(ax)
    add_header(
        fig,
        ax,
        "Seed-42 experiment ranking",
        "Top 24 rows from run_results.csv; every heatmap/logit map is evaluated against the resized pixel mask.",
    )
    for yi, value, row in zip(y, values, ranked, strict=True):
        ax.text(value + 0.008, yi, f"{value:.4f}  T={f(row, 'test_loc_val_selected_threshold'):.2f}", va="center", fontsize=8.8, color=TOKENS["ink"])
    ax.legend(
        handles=[
            Patch(facecolor=ORANGE["mid"], label="Supervised upper bound"),
            Patch(facecolor=OLIVE["mid"], label="InfoNCE MIL"),
            Patch(facecolor=BLUE["mid"], label="BCE MIL"),
            Patch(facecolor=GOLD["base"], label="LeJEPA MIL"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    save(fig, "seed42_experiment_ranking_top24")


def plot_weak_mil(rows: list[dict[str, str]]) -> None:
    weak = [r for r in rows if r["group"] != "upperbound" and r["seed"] == "42"]
    ranked = sorted(weak, key=lambda r: f(r, "test_loc_val_selected_iou_pos"), reverse=True)[:12]
    labels = [method_label(r) for r in ranked]
    values = [f(r, "test_loc_val_selected_iou_pos") for r in ranked]
    colors = [color_for_row(r) for r in ranked]

    fig, ax = plt.subplots(figsize=(11.2, 6.6))
    y = list(range(len(ranked)))
    ax.barh(y, values, color=colors, edgecolor=TOKENS["panel"], linewidth=0.8)
    ax.set_yticks(y, wrap_labels(labels, 38))
    ax.invert_yaxis()

    min_val = min(values) if values else 0.0
    max_val = max(values) if values else 0.5
    ax.set_xlim(max(0.0, min_val - 0.04), min(1.0, max_val + 0.05))
    finish_bar_axis(ax)
    add_header(
        fig,
        ax,
        "Weakly supervised MIL results",
        "Seed 42 weak-supervision settings only; values are test pixel-mask IoU at each model's validation-selected threshold.",
    )
    for yi, value, row in zip(y, values, ranked, strict=True):
        ax.text(value + 0.008, yi, f"{value:.4f}", va="center", fontsize=9, color=TOKENS["ink"])
    if values:
        ax.text(
            max(0.0, min_val - 0.02),
            len(ranked) - 0.25,
            f"Best weak MIL: {method_label(ranked[0], include_group=False)} = {values[0]:.4f}",
            fontsize=10,
            color=BLUE["dark"],
            fontweight="bold",
        )
    save(fig, "weak_mil_results_seed42")


def plot_multiseed(summary: list[dict[str, str]]) -> None:
    # Get top 24 configurations to prevent overlap/cluttering
    rows = sorted(summary, key=lambda r: f(r, "test_loc_val_selected_iou_pos_mean"), reverse=True)[:24]
    labels = [r["method"] for r in rows]
    means = [f(r, "test_loc_val_selected_iou_pos_mean") for r in rows]
    stds = [f(r, "test_loc_val_selected_iou_pos_std") for r in rows]
    colors = [color_for_row(r) for r in rows]

    fig, ax = plt.subplots(figsize=(11.5, 9.2))
    y = list(range(len(rows)))
    ax.barh(y, means, xerr=stds, color=colors, edgecolor=TOKENS["panel"], linewidth=0.8, capsize=4, ecolor=NEUTRAL["dark"])
    ax.set_yticks(y, wrap_labels(labels, 40))
    ax.invert_yaxis()

    min_mean = min(means) if means else 0.0
    max_mean = max(means) if means else 0.5
    ax.set_xlim(max(0.0, min_mean - 0.04), min(1.0, max_mean + 0.05))
    finish_bar_axis(ax, "Mean pixel-mask IoU")
    add_header(
        fig,
        ax,
        "Multi-seed robustness summary",
        "Mean ± standard deviation over evaluated random seeds; metric is validation-selected test pixel-mask IoU (top 24 shown).",
    )

    dpt_rows = [r for r in rows if r["model"] == "dpt"]
    dpt = max(dpt_rows, key=lambda r: f(r, "test_loc_val_selected_iou_pos_mean")) if dpt_rows else None

    weak_rows = [r for r in rows if r["group"] != "upperbound"]
    if weak_rows:
        best_weak = max(weak_rows, key=lambda r: f(r, "test_loc_val_selected_iou_pos_mean"))
        ax.axvline(f(best_weak, "test_loc_val_selected_iou_pos_mean"), color=BLUE["dark"], linestyle="--", linewidth=1.0, alpha=0.9)
        if dpt is not None:
            gap = f(dpt, "test_loc_val_selected_iou_pos_mean") - f(best_weak, "test_loc_val_selected_iou_pos_mean")
            ax.text(max(0.0, min_mean - 0.02), len(rows) - 0.25, f"Best DPT - best weak MIL = +{gap:.4f} IoU", fontsize=10, color=ORANGE["dark"], fontweight="bold")

    for yi, mean, std in zip(y, means, stds, strict=True):
        ax.text(mean + std + 0.006, yi, f"{mean:.4f} ± {std:.4f}", va="center", fontsize=9, color=TOKENS["ink"])
    save(fig, "multiseed_iou_mean_std")


def plot_upper_bound_gap(summary: list[dict[str, str]]) -> None:
    keep = [
        "eupe_vitb16_dpt_seg_label",
        "tipsv2_patchseg_seg_label",
        "tipsv2_abmil_lejepa",
        "tipsv2_abmil_nce",
        "tipsv2_abmil_none",
    ]
    row_map = {r["method_id"]: r for r in summary}
    rows = [row_map[k] for k in keep if k in row_map]
    if len(rows) < 2:
        return
    labels = [r["method"] for r in rows]
    means = [f(r, "test_loc_val_selected_iou_pos_mean") for r in rows]
    stds = [f(r, "test_loc_val_selected_iou_pos_std") for r in rows]
    colors = [color_for_row(r) for r in rows]

    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    y = list(range(len(rows)))
    ax.barh(y, means, xerr=stds, color=colors, edgecolor=TOKENS["panel"], linewidth=0.8, capsize=4, ecolor=NEUTRAL["dark"])
    ax.set_yticks(y, wrap_labels(labels, 40))
    ax.invert_yaxis()

    min_mean = min(means) if means else 0.0
    max_mean = max(means) if means else 0.5
    ax.set_xlim(max(0.0, min_mean - 0.04), min(1.0, max_mean + 0.05))
    ax.set_ylim(len(rows) - 0.05, -0.5)
    finish_bar_axis(ax, "Mean pixel-mask IoU")
    add_header(
        fig,
        ax,
        "Upper-bound comparison",
        "Supervised DPT/PatchSeg use dense mask supervision; ABMIL rows use only image-level labels during training.",
    )

    dpt_key = "eupe_vitb16_dpt_seg_label"
    abmil_key = "tipsv2_abmil_lejepa"
    if dpt_key in row_map and abmil_key in row_map:
        gap = f(row_map[dpt_key], "test_loc_val_selected_iou_pos_mean") - f(row_map[abmil_key], "test_loc_val_selected_iou_pos_mean")
        ax.text(
            max(0.0, min_mean - 0.02),
            len(rows) - 0.35,
            f"Gap: Best DPT upper bound - tipsv2 ABMIL LeJEPA = +{gap:.4f} IoU",
            ha="left",
            va="center",
            fontsize=10,
            color=ORANGE["dark"],
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": TOKENS["panel"], "edgecolor": TOKENS["grid"], "linewidth": 0.8},
        )
    for yi, mean, std in zip(y, means, stds, strict=True):
        ax.text(mean + std + 0.004, yi, f"{mean:.4f}", va="center", fontsize=9, color=TOKENS["ink"])
    save(fig, "upper_bound_gap_multiseed")


def plot_threshold_curves(summary: list[dict[str, str]], rows: list[dict[str, str]]) -> None:
    selectors = [
        ("upperbound", "eupe_vitb16", "dpt", "seg_label", "DPT upper bound (eupe_vitb16)", ORANGE["mid"]),
        ("upperbound", "tipsv2", "patchseg", "seg_label", "PatchSeg upper bound (tipsv2)", ORANGE["base"]),
        ("frozen", "tipsv2", "abmil", "lejepa", "ABMIL LeJEPA (tipsv2)", GOLD["base"]),
        ("frozen", "tipsv2", "abmil", "nce", "ABMIL InfoNCE (tipsv2)", OLIVE["mid"]),
        ("frozen", "tipsv2", "abmil", "none", "ABMIL BCE (tipsv2)", BLUE["mid"]),
    ]
    thresholds = [round(i / 10, 1) for i in range(1, 10)]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))

    for group, encoder, model, tuning, label, color in selectors:
        matching_runs = [r for r in rows if r["group"] == group and r["encoder"] == encoder and r["model"] == model and r["tuning"] == tuning]
        if not matching_runs:
            continue

        threshold_values = []
        for threshold in thresholds:
            vals = [f(r, f"test_loc_iou_pos@{threshold:.2f}") for r in matching_runs]
            threshold_values.append(vals)

        vals_arr = np.array(threshold_values)  # shape: (9, n_seeds)

        mean_vals = np.mean(vals_arr, axis=1)
        min_vals = np.min(vals_arr, axis=1)
        max_vals = np.max(vals_arr, axis=1)

        ax.plot(thresholds, mean_vals, marker="o", linewidth=2.0, markersize=5.5, label=label, color=color)
        ax.fill_between(thresholds, min_vals, max_vals, color=color, alpha=0.12)

        # Add open marker at mean validation-selected reported point
        sum_row = next((r for r in summary if r["group"] == group and r["encoder"] == encoder and r["model"] == model and r["tuning"] == tuning), None)
        if sum_row is not None:
            selected_threshold = f(sum_row, "test_loc_val_selected_threshold_mean")
            selected_iou = f(sum_row, "test_loc_val_selected_iou_pos_mean")
            ax.scatter([selected_threshold], [selected_iou], s=92, facecolor=TOKENS["panel"], edgecolor=color, linewidth=2.2, zorder=5)

    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0.0, 0.62)
    ax.set_xlabel("Heatmap threshold")
    ax.set_ylabel("Pixel-mask IoU")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.xaxis.grid(False)
    ax.yaxis.grid(True)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.62), frameon=False, fontsize=9.5)
    add_header(
        fig,
        ax,
        "Multi-seed threshold sensitivity",
        "Lines show mean test pixel-mask IoU over thresholds 0.10-0.90 across 5 random seeds; shaded areas represent the min-max range; open markers indicate the mean validation-selected threshold.",
    )
    fig.subplots_adjust(right=0.78)
    ax.text(0.11, 0.045, "Open marker = T_val-selected mean report point", color=TOKENS["muted"], fontsize=9)
    save(fig, "threshold_sensitivity_multiseed")


def plot_seed42_vs_multiseed(summary: list[dict[str, str]], rows: list[dict[str, str]]) -> None:
    # Filter for seed 42
    rows_seed42 = [r for r in rows if r["seed"] == "42"]
    keep = [
        ("upperbound", "eupe_vitb16", "dpt", "seg_label", "eupe_vitb16_dpt_seg_label"),
        ("upperbound", "tipsv2", "patchseg", "seg_label", "tipsv2_patchseg_seg_label"),
        ("frozen", "tipsv2", "abmil", "lejepa", "tipsv2_abmil_lejepa"),
        ("frozen", "tipsv2", "abmil", "nce", "tipsv2_abmil_nce"),
        ("frozen", "tipsv2", "abmil", "none", "tipsv2_abmil_none"),
    ]
    summary_map = {r["method_id"]: r for r in summary}
    labels = []
    seed42 = []
    means = []
    colors = []
    for group, encoder, model, tuning, method_id in keep:
        row = next((r for r in rows_seed42 if r["group"] == group and r["encoder"] == encoder and r["model"] == model and r["tuning"] == tuning), None)
        if row is None or method_id not in summary_map:
            continue
        labels.append(method_label(row))
        seed42.append(f(row, "test_loc_val_selected_iou_pos"))
        means.append(f(summary_map[method_id], "test_loc_val_selected_iou_pos_mean"))
        colors.append(color_for_row(row))

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    y = list(range(len(labels)))
    ax.scatter(seed42, y, s=80, marker="o", color=colors, edgecolor=TOKENS["panel"], linewidth=0.8, label="Seed 42")
    ax.scatter(means, y, s=88, marker="D", color=TOKENS["panel"], edgecolor=TOKENS["ink"], linewidth=1.4, label="Multi-seed mean")
    for yi, s42, mean in zip(y, seed42, means, strict=True):
        ax.plot([s42, mean], [yi, yi], color=NEUTRAL["light"], linewidth=2.0, zorder=0)
        ax.text(max(s42, mean) + 0.006, yi, f"{s42:.4f} / {mean:.4f}", va="center", fontsize=8.8, color=TOKENS["ink"])
    ax.set_yticks(y, wrap_labels(labels, 38))
    ax.invert_yaxis()

    min_val = min(min(seed42), min(means))
    max_val = max(max(seed42), max(means))
    ax.set_xlim(max(0.0, min_val - 0.04), min(1.0, max_val + 0.05))
    ax.set_xlabel("Pixel-mask IoU")
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    ax.xaxis.grid(True)
    ax.yaxis.grid(False)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=NEUTRAL["dark"], markeredgecolor=TOKENS["panel"], markersize=8, label="Seed 42 (colored by model)"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=TOKENS["panel"], markeredgecolor=TOKENS["ink"], markersize=7, label="Multi-seed mean"),
            Patch(facecolor=ORANGE["mid"], label="Supervised upper bound"),
            Patch(facecolor=OLIVE["mid"], label="InfoNCE MIL"),
            Patch(facecolor=BLUE["mid"], label="BCE MIL"),
            Patch(facecolor=GOLD["base"], label="LeJEPA MIL"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.26),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    add_header(
        fig,
        ax,
        "Seed-42 result versus multi-seed mean",
        "Dot = original seed-42 report value; diamond = mean across six seeds. This separates headline results from seed variability.",
    )
    save(fig, "seed42_vs_multiseed_mean")


def plot_auc_comparison(summary: list[dict[str, str]]) -> None:
    keep = [
        "tipsv2_abmil_lejepa",
        "tipsv2_abmil_nce",
        "tipsv2_abmil_none",
        "dinov3_abmil_lejepa",
        "dinov3_abmil_nce",
        "dinov3_abmil_none",
        "clip_abmil_lejepa",
        "clip_abmil_nce",
        "clip_abmil_none",
        "pe-core_abmil_lejepa",
        "pe-core_abmil_nce",
        "pe-core_abmil_none",
        "siglip_abmil_lejepa",
        "siglip_abmil_nce",
        "siglip_abmil_none",
    ]
    row_map = {r["method_id"]: r for r in summary}
    rows = []
    for k in keep:
        if k in row_map:
            r = row_map[k]
            try:
                clf = float(r["test_clf_roc_auc_mean"])
                loc = float(r["test_loc_pr_auc_global_mean"])
                import math
                if not math.isnan(clf) and not math.isnan(loc):
                    rows.append(r)
            except ValueError:
                pass

    if not rows:
        return

    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    # Extract coordinates first to compute exact axis limits
    clfs = [float(r["test_clf_roc_auc_mean"]) for r in rows]
    locs = [float(r["test_loc_pr_auc_global_mean"]) for r in rows]

    # Set axis limits dynamically based on range of values (excluding nan)
    ax.set_xlim(min(clfs) - 0.015, max(clfs) + 0.015)
    ax.set_ylim(min(locs) - 0.03, max(locs) + 0.04)

    for r in rows:
        clf_auc = float(r["test_clf_roc_auc_mean"])
        loc_auc = float(r["test_loc_pr_auc_global_mean"])
        color = color_for_row(r)

        # Scatter point
        ax.scatter(clf_auc, loc_auc, color=color, s=120, edgecolors=TOKENS["ink"], linewidths=1.2, zorder=3)

        # Label text
        label = method_label(r, include_group=False)
        short_label = label.replace(" / ABMIL", "").replace(" / DPT", " DPT").replace(" / PatchSeg", " PatchSeg")
        ax.text(clf_auc + 0.002, loc_auc + 0.005, short_label, fontsize=8, color=TOKENS["ink"], alpha=0.85, zorder=4)

    ax.xaxis.grid(True)
    ax.yaxis.grid(True)

    add_header(
        fig,
        ax,
        "Classification vs. Localization AUC trade-off",
        "Scatter plot comparing Test Classification ROC-AUC and Test Localization PR-AUC (Global) across models (mean ± std).",
    )
    save(fig, "auc_classification_vs_localization")


def plot_learning_curves() -> None:
    # Configurations to plot: name prefix, loss label, iou label, color, multiplier
    configs = [
        ("tipsv2_abmil_lejepa", "LeJEPA (x1e3)", "LeJEPA", GOLD["base"], 1e-3),
        ("tipsv2_abmil_nce", "InfoNCE", "InfoNCE", OLIVE["mid"], 1),
        ("tipsv2_abmil_none", "BCE", "BCE", BLUE["mid"], 1),
    ]

    seeds = ["12", "22", "32", "42", "52"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))

    for prefix, loss_label, iou_label, color, multiplier in configs:
        all_train_losses = []
        all_val_ious = []
        epochs = []

        for seed in seeds:
            path = ROOT / "outputs" / "runs" / f"{prefix}_seed{seed}" / "history.csv"
            if not path.exists():
                continue
            history = read_csv(path)
            epochs = [int(r["epoch"]) for r in history]
            all_train_losses.append([float(r["train_loss"]) * multiplier for r in history])
            all_val_ious.append([float(r["val_best_iou_pos"]) for r in history])

        if not all_train_losses:
            continue

        # Ensure inhomogeneous lengths are truncated safely (robust design)
        min_len = min(len(x) for x in all_train_losses)
        epochs = epochs[:min_len]
        all_train_losses = [x[:min_len] for x in all_train_losses]
        all_val_ious = [x[:min_len] for x in all_val_ious]

        # Convert lists of lists to 2D numpy arrays: shape (n_seeds, n_epochs)
        losses_arr = np.array(all_train_losses)
        ious_arr = np.array(all_val_ious)

        # Calculate mean, min, max across seeds (axis=0)
        mean_loss = np.mean(losses_arr, axis=0)
        min_loss = np.min(losses_arr, axis=0)
        max_loss = np.max(losses_arr, axis=0)

        mean_iou = np.mean(ious_arr, axis=0)
        min_iou = np.min(ious_arr, axis=0)
        max_iou = np.max(ious_arr, axis=0)

        # Plot Loss (mean and range)
        axes[0].plot(epochs, mean_loss, label=loss_label, color=color, linewidth=2.0)
        axes[0].fill_between(epochs, min_loss, max_loss, color=color, alpha=0.15)

        # Plot Val IoU (mean and range)
        axes[1].plot(epochs, mean_iou, label=iou_label, color=color, linewidth=2.0, linestyle="--")
        axes[1].fill_between(epochs, min_iou, max_iou, color=color, alpha=0.15)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title("Training Loss Curve")
    axes[0].legend(frameon=False, fontsize=9)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Best IoU")
    axes[1].set_title("Validation IoU Curve")
    axes[1].legend(frameon=False, fontsize=9)

    add_header(
        fig,
        axes[0],
        "Multi-seed training and validation learning curves",
        "Lines show mean values across 5 random seeds (12, 22, 32, 42, 52); shaded areas represent the min-max range.",
    )
    # Adjust subplot position to make room for header
    fig.subplots_adjust(top=0.78, wspace=0.25)
    save(fig, "learning_curves_multiseed")


def main() -> None:
    configure_style()
    rows = read_csv(REPORT_TEST)
    summary = read_csv(SEED_SUMMARY)

    # Preprocess summary to add method_id and method if not present
    for r in summary:
        if "method_id" not in r:
            r["method_id"] = f"{r['encoder']}_{r['model']}_{r['tuning']}"
        if "method" not in r:
            r["method"] = method_label(r)

    # Preprocess rows to add method_id and method if not present
    for r in rows:
        if "method_id" not in r:
            r["method_id"] = f"{r['encoder']}_{r['model']}_{r['tuning']}"
        if "method" not in r:
            r["method"] = method_label(r)

    plot_top_seed42(rows)
    plot_weak_mil(rows)
    plot_multiseed(summary)
    plot_upper_bound_gap(summary)
    plot_threshold_curves(summary, rows)
    plot_seed42_vs_multiseed(summary, rows)
    plot_auc_comparison(summary)
    plot_learning_curves()


if __name__ == "__main__":
    main()
