from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from mil.checkpoints import best_adapter_checkpoint, load_adapter_checkpoint, load_adapter_state_dict
from mil.data import FeatureDataset
from mil.metrics import best_threshold, threshold_iou
from mil.utils import auto_device, ensure_dir, project_root, seed_everything


THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]


def resolve_checkpoint(run_dir: Path, legacy_name: str) -> Path:
    index_path = run_dir / "checkpoint_index.json"
    if index_path.exists():
        return best_adapter_checkpoint(run_dir)
    return run_dir / legacy_name


class LegacyDPTSegHead(nn.Module):
    """Patch-grid DPT variant used by older checkpoints in this workspace."""

    def __init__(self, input_dim: int, grid_size: tuple[int, int], hidden_dim: int = 256) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.token_proj = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, _, _ = features.shape
        height, width = self.grid_size
        x = self.token_proj(features.float()).transpose(1, 2).reshape(batch, -1, height, width)
        logits = self.decoder(x).squeeze(1)
        return {"seg_logits": logits, "attention": torch.sigmoid(logits)}


def build_legacy_or_current_seg_head_fixed(row: dict[str, Any], cache: dict[str, Any], checkpoint: Path) -> nn.Module:
    from mil.models import DPT_IMPLEMENTATION_VERSION, build_seg_head
    state = load_adapter_checkpoint(checkpoint)
    if state is None:
        raise RuntimeError(f"Checkpoint is empty: {checkpoint}")
    state = {key.removeprefix("head."): value for key, value in state.items()}
    grid_size = tuple(cache["grid_size"])
    input_dim = int(cache["feature_dim"])
    head_name = row["model"]

    if head_name == "dpt" and row.get("dpt_implementation_version") != DPT_IMPLEMENTATION_VERSION:
        raise RuntimeError(
            "This DPT checkpoint predates the four-intermediate implementation and is intentionally invalidated. "
            "Rerun the upper-bound experiment."
        )

    if head_name == "dpt" and any(key.startswith("decoder.dpt") for key in state):
        output_size = tuple(cache.get("mask_size", [int(row["img_size"]), int(row["img_size"])]))
        model = build_seg_head(
            head_name,
            input_dim=input_dim,
            grid_size=grid_size,
            output_size=output_size,
            dpt_readout_type=str(cache.get("dpt_readout_type", "project")),
        )
    elif head_name == "dpt" and any(key.startswith("decoder.") for key in state):
        # Legacy DPT head
        model = LegacyDPTSegHead(input_dim=input_dim, grid_size=grid_size)
    else:
        output_size = tuple(cache.get("mask_size", [int(row["img_size"]), int(row["img_size"])]))
        if head_name == "patchseg":
            output_size = grid_size
        model = build_seg_head(head_name, input_dim=input_dim, grid_size=grid_size, output_size=output_size)

    model.load_state_dict(state, strict=True)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved runs with classification and localization ROC-AUC and PR-AUC.")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--root", type=Path, default=project_root())
    parser.add_argument("--output-dir", type=Path, default=project_root() / "outputs_auc_eval")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    parser.add_argument("--encoder-filter", type=str, nargs="+", default=None, help="Only evaluate these encoder names.")
    parser.add_argument("--model-filter", type=str, nargs="+", default=None, help="Only evaluate these model/head names.")
    parser.add_argument("--tuning-filter", type=str, nargs="+", default=None, help="Only evaluate these tuning/objective labels.")
    parser.add_argument("--group-filter", type=str, nargs="+", default=None, choices=["frozen", "finetune", "upperbound"], help="Only evaluate these run groups.")
    parser.add_argument("--merge-existing", action="store_true", help="Merge newly evaluated rows into existing output files instead of replacing all rows.")
    parser.add_argument("--pixel-mask-scale", type=int, default=1, help="Scale GT pixel-mask evaluation size relative to encoder img_size.")
    parser.add_argument("--limit", type=int, default=0, help="Debug limit for number of discovered runs.")
    return parser.parse_args()


def compute_roc_auc_pytorch(scores: torch.Tensor, targets: torch.Tensor) -> float:
    scores_flat = scores.flatten()
    targets_flat = targets.flatten().float()

    n_pos = targets_flat.sum().item()
    n_neg = targets_flat.numel() - n_pos
    if n_pos == 0 or n_neg == 0:
        return float('nan')

    sorted_scores, indices = torch.sort(scores_flat)
    sorted_targets = targets_flat[indices]

    # Calculate ranks with tie handling
    unique_vals, inverse_indices, counts = torch.unique_consecutive(sorted_scores, return_inverse=True, return_counts=True)
    cumsum_counts = torch.cumsum(counts, dim=0)
    end_indices = cumsum_counts
    start_indices = torch.cat([torch.tensor([0], device=counts.device), end_indices[:-1]])
    avg_ranks = start_indices.float() + (counts.float() + 1.0) / 2.0

    ranks = avg_ranks[inverse_indices]
    pos_rank_sum = (ranks * sorted_targets).sum().item()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_pr_auc_pytorch(scores: torch.Tensor, targets: torch.Tensor) -> float:
    scores_flat = scores.flatten()
    targets_flat = targets.flatten().float()

    n_pos = targets_flat.sum().item()
    if n_pos == 0:
        return float('nan')

    sorted_scores, indices = torch.sort(scores_flat, descending=True)
    sorted_targets = targets_flat[indices]

    tp = torch.cumsum(sorted_targets, dim=0)
    precision = tp / torch.arange(1, len(sorted_targets) + 1, device=tp.device).float()

    ap = (precision * sorted_targets).sum().item() / n_pos
    return ap


def compute_localization_auc_metrics(
    heatmaps: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float]:
    # Normalize heatmaps using min-max per image
    flat = heatmaps.flatten(start_dim=1)
    mins = flat.min(dim=1).values[:, None, None]
    maxs = flat.max(dim=1).values[:, None, None]
    heatmaps = (heatmaps - mins) / (maxs - mins + 1e-6)

    # We evaluate localization AUCs only on positive bags (where labels == 1)
    positive = (labels == 1)
    if not positive.any():
        return {
            "loc_roc_auc_global": float("nan"),
            "loc_pr_auc_global": float("nan"),
            "loc_roc_auc_mean": float("nan"),
            "loc_pr_auc_mean": float("nan"),
        }

    pos_heatmaps = heatmaps[positive]
    pos_masks = masks[positive]

    # 1. Global pooled AUCs
    loc_roc_auc_global = compute_roc_auc_pytorch(pos_heatmaps, pos_masks)
    loc_pr_auc_global = compute_pr_auc_pytorch(pos_heatmaps, pos_masks)

    # 2. Mean per-image AUCs
    roc_aucs = []
    pr_aucs = []
    for i in range(pos_heatmaps.shape[0]):
        h = pos_heatmaps[i]
        m = pos_masks[i]

        # Skip if mask is entirely 0 or entirely 1 (since AUC is undefined)
        if m.sum().item() == 0 or m.sum().item() == m.numel():
            continue

        r_auc = compute_roc_auc_pytorch(h, m)
        p_auc = compute_pr_auc_pytorch(h, m)

        if not math.isnan(r_auc):
            roc_aucs.append(r_auc)
        if not math.isnan(p_auc):
            pr_aucs.append(p_auc)

    loc_roc_auc_mean = float(np.mean(roc_aucs)) if roc_aucs else float("nan")
    loc_pr_auc_mean = float(np.mean(pr_aucs)) if pr_aucs else float("nan")

    return {
        "loc_roc_auc_global": loc_roc_auc_global,
        "loc_pr_auc_global": loc_pr_auc_global,
        "loc_roc_auc_mean": loc_roc_auc_mean,
        "loc_pr_auc_mean": loc_pr_auc_mean,
    }


def compute_localization_iou_metrics(
    heatmaps: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
    thresholds: list[float],
) -> dict[str, float]:
    metrics = threshold_iou(heatmaps, masks, labels, thresholds)
    threshold, iou = best_threshold(metrics, prefix="iou_pos")
    output = {f"loc_{key}": value for key, value in metrics.items()}
    output["loc_best_threshold"] = threshold
    output["loc_best_iou_pos"] = iou
    return output


@torch.inference_mode()
def evaluate_mil_features_auc(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    grid_size: tuple[int, int],
    thresholds: list[float],
) -> dict[str, float]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_attention: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in loader:
        features = batch["features"].to(device)
        labels = batch["label"].to(device)
        output = model(features)

        all_logits.append(output["logits"].detach())
        all_attention.append(output["attention"].detach().reshape(-1, *grid_size))
        all_masks.append(batch["pixel_mask"].to(device).detach())
        all_labels.append(labels.detach())

    logits_cat = torch.cat(all_logits, dim=0)
    attention_cat = torch.cat(all_attention, dim=0)
    masks_cat = torch.cat(all_masks, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)

    # 1. Bag-level classification AUCs
    probs_cat = torch.softmax(logits_cat, dim=1)[:, 1]
    clf_roc_auc = compute_roc_auc_pytorch(probs_cat, labels_cat)
    clf_pr_auc = compute_pr_auc_pytorch(probs_cat, labels_cat)

    # 2. Pixel-level localization AUCs
    # Upscale attention to match pixel mask size
    attn_4d = attention_cat.unsqueeze(1)
    upscaled_attn = F.interpolate(
        attn_4d,
        size=masks_cat.shape[1:],
        mode="bilinear",
        align_corners=False
    ).squeeze(1)

    loc_metrics = {
        **compute_localization_auc_metrics(upscaled_attn, masks_cat, labels_cat),
        **compute_localization_iou_metrics(upscaled_attn, masks_cat, labels_cat, thresholds),
    }

    return {
        "clf_roc_auc": clf_roc_auc,
        "clf_pr_auc": clf_pr_auc,
        **loc_metrics
    }


@torch.inference_mode()
def evaluate_seg_features_auc(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: list[float],
) -> dict[str, float]:
    model.eval()
    all_heatmaps: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in loader:
        pixel_masks = batch["pixel_mask"].to(device)
        if "image" in batch:
            output = model(batch["image"].to(device))
        elif "class_tokens" in batch:
            features = batch["features"].to(device)
            output = model(features, batch["class_tokens"].to(device))
        else:
            features = batch["features"].to(device)
            output = model(features)
        logits = output["seg_logits"]

        probs = torch.sigmoid(logits).detach()
        all_heatmaps.append(probs)
        all_masks.append(pixel_masks.detach())
        all_labels.append(batch["label"].to(device).detach())

    heatmaps_cat = torch.cat(all_heatmaps, dim=0)
    masks_cat = torch.cat(all_masks, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)

    # Upscale if heatmap shape does not match pixel mask shape
    if heatmaps_cat.shape[1:] != masks_cat.shape[1:]:
        heatmaps_4d = heatmaps_cat.unsqueeze(1)
        upscaled = F.interpolate(
            heatmaps_4d,
            size=masks_cat.shape[1:],
            mode="bilinear",
            align_corners=False
        ).squeeze(1)
    else:
        upscaled = heatmaps_cat

    loc_metrics = {
        **compute_localization_auc_metrics(upscaled, masks_cat, labels_cat),
        **compute_localization_iou_metrics(upscaled, masks_cat, labels_cat, thresholds),
    }

    return {
        "clf_roc_auc": float("nan"),
        "clf_pr_auc": float("nan"),
        **loc_metrics
    }


@torch.inference_mode()
def evaluate_mil_images_auc(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    grid_size: tuple[int, int],
    thresholds: list[float],
) -> dict[str, float]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_attention: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        output = model(images)

        all_logits.append(output["logits"].detach())
        all_attention.append(output["attention"].detach().reshape(-1, *grid_size))
        all_masks.append(batch["pixel_mask"].to(device).detach())
        all_labels.append(labels.detach())

    logits_cat = torch.cat(all_logits, dim=0)
    attention_cat = torch.cat(all_attention, dim=0)
    masks_cat = torch.cat(all_masks, dim=0)
    labels_cat = torch.cat(all_labels, dim=0)

    probs_cat = torch.softmax(logits_cat, dim=1)[:, 1]
    clf_roc_auc = compute_roc_auc_pytorch(probs_cat, labels_cat)
    clf_pr_auc = compute_pr_auc_pytorch(probs_cat, labels_cat)

    attn_4d = attention_cat.unsqueeze(1)
    upscaled_attn = F.interpolate(
        attn_4d,
        size=masks_cat.shape[1:],
        mode="bilinear",
        align_corners=False
    ).squeeze(1)

    loc_metrics = {
        **compute_localization_auc_metrics(upscaled_attn, masks_cat, labels_cat),
        **compute_localization_iou_metrics(upscaled_attn, masks_cat, labels_cat, thresholds),
    }

    return {
        "clf_roc_auc": clf_roc_auc,
        "clf_pr_auc": clf_pr_auc,
        **loc_metrics
    }


def evaluate_one_auc(
    root: Path,
    data_root: Path,
    summary_path: Path,
    row: dict[str, Any],
    group: str,
    checkpoint: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    pixel_mask_scale: int,
    thresholds: list[float],
) -> dict[str, Any]:
    from mil.evaluate_pixel_mask import (
        load_feature_cache,
        with_scaled_pixel_masks,
        feature_loaders,
        pixel_loaders_for_finetune,
    )
    from mil.models import build_head
    from mil.utils import seed_everything
    from mil.train_finetune import configure_model, load_trainable_state_dict, grid_size_for_encoder

    seed_everything(int(row["seed"]))

    if group == "frozen":
        cache, cache_path = load_feature_cache(root, summary_path, row, data_root)
        eval_mask_size = int(cache["img_size"]) * pixel_mask_scale
        cache = with_scaled_pixel_masks(cache, data_root, int(row["seed"]), eval_mask_size)
        val_loader, test_loader = feature_loaders(cache, batch_size, num_workers)
        model = build_head(row["model"], input_dim=int(cache["feature_dim"]))
        state = load_adapter_checkpoint(checkpoint)
        if state is None:
            raise RuntimeError(f"Checkpoint is empty: {checkpoint}")
        head_state = {
            key.removeprefix("head."): value
            for key, value in state.items()
            if not key.startswith(("auxiliary_projector.", "contrastive_projector."))
        }
        model.load_state_dict(head_state, strict=True)
        model.to(device)
        grid_size = tuple(cache["grid_size"])
        val_metrics = evaluate_mil_features_auc(model, val_loader, device, grid_size, thresholds)
        test_metrics = evaluate_mil_features_auc(model, test_loader, device, grid_size, thresholds)

    elif group == "finetune":
        val_loader, test_loader, metadata = pixel_loaders_for_finetune(
            data_root,
            row["encoder"],
            int(row["seed"]),
            batch_size,
            num_workers,
            pixel_mask_scale,
        )
        model, model_meta = configure_model(row["encoder"], row["model"], row["tuning"], device)
        state = load_adapter_checkpoint(checkpoint)
        if state is None:
            raise RuntimeError(f"Checkpoint is empty: {checkpoint}")
        state = {key: value for key, value in state.items() if not key.startswith(("auxiliary_projector.", "contrastive_projector."))}
        load_trainable_state_dict(model, state)
        grid_size = grid_size_for_encoder(row["encoder"])
        val_metrics = evaluate_mil_images_auc(model, val_loader, device, grid_size, thresholds)
        test_metrics = evaluate_mil_images_auc(model, test_loader, device, grid_size, thresholds)

    elif row.get("tuning", "frozen") == "frozen":
        cache, cache_path = load_feature_cache(root, summary_path, row, data_root)
        eval_mask_size = int(cache["img_size"]) * pixel_mask_scale
        cache = with_scaled_pixel_masks(cache, data_root, int(row["seed"]), eval_mask_size)
        val_loader, test_loader = feature_loaders(cache, batch_size, num_workers)
        model = build_legacy_or_current_seg_head_fixed(row, cache, checkpoint)
        model.to(device)
        val_metrics = evaluate_seg_features_auc(model, val_loader, device, thresholds)
        test_metrics = evaluate_seg_features_auc(model, test_loader, device, thresholds)

    else:  # online UB-LoRA
        from mil.train_upperbound import configure_online_model
        from mil.encoders import requested_encoder_specs

        val_loader, test_loader, loader_meta = pixel_loaders_for_finetune(
            data_root,
            row["encoder"],
            int(row.get("split_seed", 1234)),
            batch_size,
            num_workers,
            pixel_mask_scale,
        )
        spec = requested_encoder_specs()[row["encoder"]]
        metadata = {
            "grid_size": (spec.image_size // spec.patch_size, spec.image_size // spec.patch_size),
            "mask_size": (spec.image_size, spec.image_size),
        }
        model, _ = configure_online_model(row["encoder"], row["model"], row["tuning"], metadata, device)
        load_adapter_state_dict(model, load_adapter_checkpoint(checkpoint))
        val_metrics = evaluate_seg_features_auc(model, val_loader, device, thresholds)
        test_metrics = evaluate_seg_features_auc(model, test_loader, device, thresholds)

    record = {
        "encoder": row["encoder"],
        "model": row["model"],
        "tuning": row.get("display_tuning", row.get("tuning", "seg_label" if group == "upperbound" else "frozen")),
        "seed": int(row["seed"]),
        "group": group,
        "source": str(summary_path.relative_to(root)) if root in summary_path.parents else str(summary_path),
    }

    for k, v in val_metrics.items():
        record[f"val_{k}"] = v
    for k, v in test_metrics.items():
        record[f"test_{k}"] = v
    val_threshold = float(val_metrics["loc_best_threshold"])
    record["test_loc_val_selected_threshold"] = val_threshold
    record["test_loc_val_selected_iou_pos"] = float(test_metrics[f"loc_iou_pos@{val_threshold:.2f}"])

    return record


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def result_key(row: dict[str, Any]) -> tuple[str, str, str, int, str]:
    return (
        str(row["encoder"]),
        str(row["model"]),
        str(row["tuning"]),
        int(row["seed"]),
        str(row["group"]),
    )


def load_existing_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of result rows in {path}")
    return rows


def discover_runs_from_dirs(root: Path) -> list[dict[str, Any]]:
    from mil.encoders import requested_encoder_specs
    specs = requested_encoder_specs()

    runs = []

    # 1. Discover frozen MIL runs
    frozen_runs_dir = root / "outputs" / "runs"
    if frozen_runs_dir.exists():
        run_names = {path.name for path in frozen_runs_dir.iterdir() if path.is_dir()}
        for run_dir in frozen_runs_dir.iterdir():
            if not run_dir.is_dir():
                continue
            name = run_dir.name
            if "_seed" in name:
                parts = name.split("_seed")
                seed = int(parts[1])
                prefix = parts[0]

                parsed = None
                for model_name in ("abmil", "transmil"):
                    for objective in ("none", "nce", "nce_balanced", "lejepa", "nce_direct", "lejepa_direct"):
                        suffix = f"_{model_name}_{objective}"
                        if prefix.endswith(suffix):
                            parsed = (prefix[: -len(suffix)], model_name, objective)
                            break
                    if parsed is not None:
                        break
                    legacy_suffix = f"_{model_name}"
                    if prefix.endswith(legacy_suffix):
                        encoder = prefix[: -len(legacy_suffix)]
                        none_run_name = f"{encoder}_{model_name}_none_seed{seed}"
                        if none_run_name in run_names:
                            parsed = None
                        else:
                            parsed = (encoder, model_name, "none")
                        break

                if parsed is not None:
                    encoder, model, tuning = parsed
                else:
                    continue

                checkpoint = resolve_checkpoint(run_dir, "best_head.pt")
                if checkpoint.exists():
                    img_size = specs[encoder].image_size if encoder in specs else 256
                    runs.append({
                        "summary_path": root / "outputs" / "summary.json",
                        "row": {
                            "encoder": encoder,
                            "model": model,
                            "seed": seed,
                            "img_size": img_size,
                            "tuning": tuning,
                        },
                        "group": "frozen",
                        "run_dir": run_dir,
                        "checkpoint": checkpoint,
                    })

    # 2. Discover upperbound runs
    upperbound_runs_dir = root / "outputs_upperbound" / "runs"
    if upperbound_runs_dir.exists():
        for run_dir in upperbound_runs_dir.iterdir():
            if not run_dir.is_dir():
                continue
            name = run_dir.name
            if "_seed" in name:
                parts = name.split("_seed")
                seed = int(parts[1])
                prefix = parts[0]
                parsed = None
                for model_name in ("dpt", "patchseg"):
                    for tuning_name in ("frozen", "lora4", "lora8"):
                        suffix = f"_{model_name}_{tuning_name}"
                        if prefix.endswith(suffix):
                            parsed = (prefix[: -len(suffix)], model_name, tuning_name)
                            break
                    if parsed is not None:
                        break
                if parsed is None:
                    continue
                encoder, model, tuning = parsed

                checkpoint = resolve_checkpoint(run_dir, "best_seg_head.pt")
                if checkpoint.exists():
                    img_size = specs[encoder].image_size if encoder in specs else 256
                    row_metadata: dict[str, Any] = {}
                    metrics_path = run_dir / "metrics.json"
                    if metrics_path.exists():
                        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                        for key in (
                            "split_seed",
                            "dpt_implementation_version",
                            "dpt_feature_cache_version",
                            "dpt_intermediate_layers",
                            "dpt_readout_type",
                        ):
                            if key in metrics:
                                row_metadata[key] = metrics[key]
                    runs.append({
                        "summary_path": root / "outputs_upperbound" / "summary.json",
                        "row": {
                            "encoder": encoder,
                            "model": model,
                            "seed": seed,
                            "img_size": img_size,
                            "tuning": tuning,
                            **row_metadata,
                        },
                        "group": "upperbound",
                        "run_dir": run_dir,
                        "checkpoint": checkpoint,
                    })

    # 3. Discover finetune runs (from outputs_finetune and outputs_finetune_aug)
    for finetune_dir_name in ["outputs_finetune", "outputs_finetune_aug"]:
        finetune_runs_dir = root / finetune_dir_name / "runs"
        if finetune_runs_dir.exists():
            for run_dir in finetune_runs_dir.iterdir():
                if not run_dir.is_dir():
                    continue
                name = run_dir.name
                if "_seed" in name:
                    parts = name.split("_seed")
                    seed = int(parts[1])
                    prefix = parts[0]
                    parsed = None
                    for model_name in ("abmil", "transmil"):
                        for tuning_name in ("full", "lora4", "lora8"):
                            for objective in ("none", "nce", "nce_balanced", "lejepa", "nce_direct", "lejepa_direct"):
                                suffix = f"_{model_name}_{tuning_name}_{objective}"
                                if prefix.endswith(suffix):
                                    parsed = (
                                        prefix[: -len(suffix)],
                                        model_name,
                                        tuning_name,
                                        f"{tuning_name}_{objective}",
                                    )
                                    break
                            if parsed is not None:
                                break
                            legacy_suffix = f"_{model_name}_{tuning_name}"
                            if prefix.endswith(legacy_suffix):
                                encoder = prefix[: -len(legacy_suffix)]
                                parsed = (encoder, model_name, tuning_name, tuning_name)
                                break
                        if parsed is not None:
                            break

                    if parsed is not None:
                        encoder, model, tuning, display_tuning = parsed

                        checkpoint = resolve_checkpoint(run_dir, "best_trainable.pt")
                        if checkpoint.exists():
                            img_size = specs[encoder].image_size if encoder in specs else 256
                            runs.append({
                                "summary_path": root / finetune_dir_name / "summary.json",
                                "row": {
                                    "encoder": encoder,
                                    "model": model,
                                    "seed": seed,
                                    "img_size": img_size,
                                    "tuning": tuning,
                                    "display_tuning": display_tuning,
                                },
                                "group": "finetune",
                                "run_dir": run_dir,
                                "checkpoint": checkpoint,
                            })

    return runs


def summarize_results(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in rows:
        key = (row["encoder"], row["model"], row["tuning"], row["group"])
        grouped[key].append(row)

    summaries = []
    for key, values in grouped.items():
        encoder, model, tuning, group = key

        summary = {
            "encoder": encoder,
            "model": model,
            "tuning": tuning,
            "group": group,
            "n_seeds": len(values),
        }

        metrics = [
            "clf_roc_auc", "clf_pr_auc",
            "loc_roc_auc_global", "loc_pr_auc_global",
            "loc_roc_auc_mean", "loc_pr_auc_mean",
            "loc_best_iou_pos", "loc_best_threshold",
        ]

        for metric in metrics:
            for split in ["val", "test"]:
                col = f"{split}_{metric}"
                arr = np.array([row[col] for row in values if not math.isnan(row[col])], dtype=np.float64)
                if len(arr) > 0:
                    summary[f"{col}_mean"] = float(arr.mean())
                    summary[f"{col}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
                else:
                    summary[f"{col}_mean"] = float("nan")
                    summary[f"{col}_std"] = float("nan")

        for col in ["test_loc_val_selected_iou_pos", "test_loc_val_selected_threshold"]:
            arr = np.array([row[col] for row in values if not math.isnan(row[col])], dtype=np.float64)
            if len(arr) > 0:
                summary[f"{col}_mean"] = float(arr.mean())
                summary[f"{col}_std"] = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            else:
                summary[f"{col}_mean"] = float("nan")
                summary[f"{col}_std"] = float("nan")

        summaries.append(summary)

    return summaries


def make_markdown_report(summaries: list[dict[str, Any]]) -> str:
    def sort_key(s):
        group_ord = {"frozen": 0, "finetune": 1, "upperbound": 2}.get(s["group"], 3)
        tuning_ord = {"frozen": 0, "none": 1, "nce": 2, "nce_balanced": 3, "nce_direct": 4, "lejepa": 5, "lejepa_direct": 6, "full": 7, "lora4": 8, "lora8": 9}.get(s["tuning"], 10)
        return (group_ord, s["encoder"], s["model"], tuning_ord)

    sorted_summaries = sorted(summaries, key=sort_key)

    clf_lines = [
        "## 📊 Bag-Level Classification Performance (ROC-AUC & PR-AUC)",
        "",
        "The metrics are reported as **mean ± standard deviation** across random seeds:",
        "",
        "| Encoder Name | Model / Head | Split | Clf ROC-AUC | Clf PR-AUC |",
        "| :--- | :--- | :---: | :---: | :---: |"
    ]

    for s in sorted_summaries:
        if s["group"] == "upperbound":
            continue

        encoder_label = f"**{s['encoder']}**"
        model_label = f"{s['model']} ({s['tuning']})"

        for split in ["Val", "Test"]:
            split_key = split.lower()
            roc_mean = s[f"{split_key}_clf_roc_auc_mean"]
            roc_std = s[f"{split_key}_clf_roc_auc_std"]
            pr_mean = s[f"{split_key}_clf_pr_auc_mean"]
            pr_std = s[f"{split_key}_clf_pr_auc_std"]

            roc_str = f"{roc_mean:.4f} ± {roc_std:.4f}" if not math.isnan(roc_mean) else "N/A"
            pr_str = f"{pr_mean:.4f} ± {pr_std:.4f}" if not math.isnan(pr_mean) else "N/A"

            clf_lines.append(f"| {encoder_label} | {model_label} | {split} | {roc_str} | {pr_str} |")
            encoder_label = ""

    loc_lines = [
        "",
        "## 📍 Pixel-Level Localization Performance (ROC-AUC & PR-AUC)",
        "",
        "Evaluated on positive bags only. Reporting both **Global (pooled)** and **Mean (averaged per-image)** metrics across seeds:",
        "",
        "| Encoder Name | Model / Head | Split | Loc ROC-AUC (Global) | Loc PR-AUC (Global) | Loc ROC-AUC (Mean) | Loc PR-AUC (Mean) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
    ]

    for s in sorted_summaries:
        encoder_label = f"**{s['encoder']}**"
        model_label = f"{s['model']}"
        if s["group"] == "upperbound":
            model_label += f" ({s['tuning']})"
        else:
            model_label += f" ({s['tuning']})"

        for split in ["Val", "Test"]:
            split_key = split.lower()

            rg_mean = s[f"{split_key}_loc_roc_auc_global_mean"]
            rg_std = s[f"{split_key}_loc_roc_auc_global_std"]
            pg_mean = s[f"{split_key}_loc_pr_auc_global_mean"]
            pg_std = s[f"{split_key}_loc_pr_auc_global_std"]

            rm_mean = s[f"{split_key}_loc_roc_auc_mean_mean"]
            rm_std = s[f"{split_key}_loc_roc_auc_mean_std"]
            pm_mean = s[f"{split_key}_loc_pr_auc_mean_mean"]
            pm_std = s[f"{split_key}_loc_pr_auc_mean_std"]

            rg_str = f"{rg_mean:.4f} ± {rg_std:.4f}" if not math.isnan(rg_mean) else "N/A"
            pg_str = f"{pg_mean:.4f} ± {pg_std:.4f}" if not math.isnan(pg_mean) else "N/A"
            rm_str = f"{rm_mean:.4f} ± {rm_std:.4f}" if not math.isnan(rm_mean) else "N/A"
            pm_str = f"{pm_mean:.4f} ± {pm_std:.4f}" if not math.isnan(pm_mean) else "N/A"

            loc_lines.append(f"| {encoder_label} | {model_label} | {split} | {rg_str} | {pg_str} | {rm_str} | {pm_str} |")
            encoder_label = ""

    iou_lines = [
        "",
        "## 🎯 Pixel-Level Localization IoU",
        "",
        "Heatmaps are min-max normalized per image and thresholded. The primary test IoU uses the threshold selected by validation positive-mask IoU.",
        "",
        "| Encoder Name | Model / Head | Val Best IoU | Val Threshold | Test IoU @ Val Threshold | Test Best IoU | Test Best Threshold |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for s in sorted_summaries:
        encoder_label = f"**{s['encoder']}**"
        model_label = f"{s['model']} ({s['tuning']})"

        val_iou = s["val_loc_best_iou_pos_mean"]
        val_iou_std = s["val_loc_best_iou_pos_std"]
        val_threshold = s["val_loc_best_threshold_mean"]
        selected_iou = s["test_loc_val_selected_iou_pos_mean"]
        selected_iou_std = s["test_loc_val_selected_iou_pos_std"]
        test_iou = s["test_loc_best_iou_pos_mean"]
        test_iou_std = s["test_loc_best_iou_pos_std"]
        test_threshold = s["test_loc_best_threshold_mean"]

        val_iou_str = f"{val_iou:.4f} ± {val_iou_std:.4f}" if not math.isnan(val_iou) else "N/A"
        val_threshold_str = f"{val_threshold:.2f}" if not math.isnan(val_threshold) else "N/A"
        selected_iou_str = f"{selected_iou:.4f} ± {selected_iou_std:.4f}" if not math.isnan(selected_iou) else "N/A"
        test_iou_str = f"{test_iou:.4f} ± {test_iou_std:.4f}" if not math.isnan(test_iou) else "N/A"
        test_threshold_str = f"{test_threshold:.2f}" if not math.isnan(test_threshold) else "N/A"

        iou_lines.append(
            f"| {encoder_label} | {model_label} | {val_iou_str} | {val_threshold_str} | "
            f"{selected_iou_str} | {test_iou_str} | {test_threshold_str} |"
        )

    report = [
        "# ROC-AUC, PR-AUC & IoU Evaluation Report",
        "",
        "This report evaluates the vision encoders and decoder heads on the rice crop lesion dataset.",
        "It provides threshold-free AUC metrics plus thresholded pixel-mask IoU for localization quality.",
        "",
        *clf_lines,
        *loc_lines,
        *iou_lines,
    ]

    return "\n".join(report) + "\n"


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    out_dir = ensure_dir(args.output_dir)
    device = auto_device() if args.device == "auto" else torch.device(args.device)

    runs = discover_runs_from_dirs(root)

    if args.encoder_filter:
        allowed = set(args.encoder_filter)
        runs = [item for item in runs if item["row"].get("encoder") in allowed]
    if args.model_filter:
        allowed = set(args.model_filter)
        runs = [item for item in runs if item["row"].get("model") in allowed]
    if args.tuning_filter:
        allowed = set(args.tuning_filter)
        runs = [item for item in runs if item["row"].get("tuning", "seg_label" if item["group"] == "upperbound" else "frozen") in allowed]
    if args.group_filter:
        allowed = set(args.group_filter)
        runs = [item for item in runs if item["group"] in allowed]

    if args.limit > 0:
        runs = runs[:args.limit]

    print(f"device={device} discovered_runs={len(runs)}")

    results = []
    failures = []
    selected_keys = {
        (
            str(item["row"]["encoder"]),
            str(item["row"]["model"]),
            str(item["row"].get("tuning", "seg_label" if item["group"] == "upperbound" else "frozen")),
            int(item["row"]["seed"]),
            str(item["group"]),
        )
        for item in runs
    }

    for idx, item in enumerate(runs, start=1):
        row = item["row"]
        tuning = row.get("tuning", "seg_label" if item["group"] == "upperbound" else "frozen")
        label = f"{row['encoder']}/{row['model']}/{tuning}/seed{row['seed']} [{item['group']}]"
        print(f"[{idx}/{len(runs)}] Evaluating {label}...", flush=True)
        try:
            record = evaluate_one_auc(
                root,
                args.data_root,
                item["summary_path"],
                row,
                item["group"],
                item["checkpoint"],
                args.batch_size,
                args.num_workers,
                device,
                args.pixel_mask_scale,
                args.thresholds,
            )
            results.append(record)
        except Exception as exc:
            failures.append({
                "encoder": row.get("encoder"),
                "model": row.get("model"),
                "seed": row.get("seed"),
                "group": item["group"],
                "reason": f"{type(exc).__name__}: {exc}"
            })
            print(f"  Failed: {exc}", flush=True)

    print(f"Evaluation complete. success={len(results)} failures={len(failures)}")

    if args.merge_existing:
        existing = load_existing_results(out_dir / "run_results.json")
        kept = [row for row in existing if result_key(row) not in selected_keys]
        results = kept + results
        print(f"Merged with existing results. kept={len(kept)} total={len(results)}", flush=True)

    # Save individual run results
    write_csv(out_dir / "run_results.csv", results)
    with (out_dir / "run_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Summarize and save aggregated results
    summaries = summarize_results(results)
    write_csv(out_dir / "aggregated_results.csv", summaries)
    with (out_dir / "aggregated_results.json").open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    # Make and save markdown report
    md_report = make_markdown_report(summaries)
    (out_dir / "summary.md").write_text(md_report, encoding="utf-8")

    print(f"Wrote outputs to {out_dir}")
    print(f"Wrote summary report to {out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
