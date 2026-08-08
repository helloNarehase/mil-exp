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
from torch.utils.data import DataLoader, Dataset

from .checkpoints import best_adapter_checkpoint, load_adapter_checkpoint, load_adapter_state_dict
from .data import (
    DEFAULT_SPLIT_SEED,
    FeatureDataset,
    build_mask_by_image,
    build_records,
    make_image_transform,
    resize_mask,
)
from .encoders import requested_encoder_specs
from .metrics import best_threshold, threshold_iou
from .models import DPT_IMPLEMENTATION_VERSION, build_head, build_seg_head
from .train import _collate_features, ensure_pixel_masks_in_cache
from .train_finetune import configure_model, grid_size_for_encoder, load_trainable_state_dict
from .train_upperbound import segmentation_loss
from .utils import auto_device, ensure_dir, project_root, seed_everything


THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
SEED_ORDER = [10, 11, 12, 13, 14, 42]


class PixelTileDataset(Dataset):
    def __init__(
        self,
        records: list[Any],
        masks_by_image: dict[int, np.ndarray],
        split: str,
        img_size: int,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        mask_size: int | None = None,
    ) -> None:
        self.records = [record for record in records if record.split == split]
        if not self.records:
            raise ValueError(f"No records found for split '{split}'.")
        self.masks_by_image = masks_by_image
        self.img_size = img_size
        self.mask_size = mask_size or img_size
        self.transform = make_image_transform(img_size, mean, std)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        from PIL import Image

        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        pixel_mask = resize_mask(self.masks_by_image[record.image_id], (self.mask_size, self.mask_size))
        return {
            "image": self.transform(image),
            "label": torch.tensor(record.label, dtype=torch.long),
            "pixel_mask": pixel_mask,
            "file_name": record.file_name,
        }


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-evaluate saved runs with pixel-mask IoU.")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--root", type=Path, default=project_root())
    parser.add_argument("--output-dir", type=Path, default=project_root() / "outputs_pixel_mask_eval")
    parser.add_argument("--summary", type=Path, action="append", default=None, help="Specific summary.json to evaluate.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--thresholds", type=float, nargs="+", default=THRESHOLDS)
    parser.add_argument("--encoder-filter", type=str, nargs="+", default=None, help="Only evaluate these encoder names.")
    parser.add_argument("--pixel-mask-scale", type=int, default=1, help="Scale GT pixel-mask evaluation size relative to encoder img_size.")
    parser.add_argument("--limit", type=int, default=0, help="Debug limit for number of discovered runs.")
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    ensure_dir(path.parent)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: csv_value(row.get(key, "")) for key in fieldnames})


def csv_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return ""
        return f"{value:.10g}"
    if isinstance(value, (list, tuple)):
        return json.dumps(value)
    return value


def device_from_arg(value: str) -> torch.device:
    if value == "auto":
        return auto_device()
    return torch.device(value)


def discover_summary_paths(root: Path, explicit: list[Path] | None) -> list[Path]:
    if explicit:
        return sorted(path.resolve() for path in explicit)
    candidates = []
    for path in root.rglob("summary.json"):
        if "outputs_pixel_mask_eval" in path.parts:
            continue
        try:
            rows = load_json(path)
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and {"encoder", "model", "seed"}.issubset(rows[0]):
            candidates.append(path)
    return sorted(candidates)


def group_for(path: Path, row: dict[str, Any]) -> str:
    if row.get("model") in {"patchseg", "dpt"} or row.get("head") in {"patchseg", "dpt"}:
        return "upperbound"
    if row.get("tuning") is not None:
        return "finetune"
    return "frozen"


def run_dir_for(summary_path: Path, row: dict[str, Any], group: str) -> Path:
    run_name = f"{row['encoder']}_{row['model']}"
    if group in {"finetune", "upperbound"}:
        run_name += f"_{row['tuning']}"
    run_name += f"_seed{row['seed']}"
    return summary_path.parent / "runs" / run_name


def checkpoint_for(run_dir: Path, group: str) -> Path:
    if (run_dir / "checkpoint_index.json").exists():
        return best_adapter_checkpoint(run_dir)
    if group == "frozen":
        return run_dir / "best_head.pt"
    if group == "finetune":
        return run_dir / "best_trainable.pt"
    return run_dir / "best_seg_head.pt"


def method_id(row: dict[str, Any], group: str) -> str:
    if group == "frozen":
        return f"{row['encoder']}_{row['model']}_frozen"
    if group == "finetune":
        return f"{row['encoder']}_{row['model']}_{row['tuning']}"
    return f"{row['encoder']}_{row['model']}_seg_label"


def method_label(row: dict[str, Any], group: str) -> str:
    if group == "frozen":
        return f"{row['encoder']} / {row['model'].upper()} / frozen"
    if group == "finetune":
        tuning = str(row["tuning"])
        tuning_label = tuning.replace("lora", "LoRA r=") if tuning.startswith("lora") else tuning.title()
        return f"{row['encoder']} / {row['model'].upper()} / {tuning_label}"
    return f"{row['encoder']} / {row['model'].upper()} / seg-label"


def source_label(summary_path: Path, root: Path) -> str:
    try:
        return str(summary_path.relative_to(root))
    except ValueError:
        return str(summary_path)


def find_feature_cache(root: Path, summary_path: Path, row: dict[str, Any]) -> Path:
    encoder = row["encoder"]
    seed = int(row["seed"])
    split_seed = int(row.get("split_seed", DEFAULT_SPLIT_SEED))
    image_size = int(row["img_size"])
    name = f"{encoder}_img{image_size}_split{split_seed}.pt"
    legacy_name = f"{encoder}_img{image_size}_seed{seed}.pt"
    candidates = []
    dpt_cache_version = row.get("dpt_feature_cache_version")
    if row.get("model") == "dpt" and dpt_cache_version:
        dpt_name = f"{encoder}_img{image_size}_split{split_seed}_{dpt_cache_version}.pt"
        candidates.extend(
            [
                summary_path.parent / "dpt_features" / dpt_name,
                root / "outputs" / "dpt_features" / dpt_name,
            ]
        )
    candidates.extend([
        summary_path.parent / "features" / name,
        root / "outputs" / "features" / name,
        summary_path.parent / "features" / legacy_name,
        root / "outputs" / "features" / legacy_name,
    ])
    if "upperbound_seed" in summary_path.parent.name:
        candidates.append(root / "outputs_multiseed" / f"frozen_seed{seed}" / "features" / legacy_name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(root.glob(f"**/features/{name}"))
    matches = [match for match in matches if "outputs_pixel_mask_eval" not in match.parts]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Missing feature cache for {name}")


def collate_pixel_images(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch]),
        "pixel_mask": torch.stack([item["pixel_mask"] for item in batch]),
        "file_name": [item["file_name"] for item in batch],
    }


def pixel_loaders_for_finetune(
    data_root: Path,
    encoder_name: str,
    seed: int,
    batch_size: int,
    num_workers: int,
    pixel_mask_scale: int = 1,
) -> tuple[DataLoader, DataLoader, dict[str, Any]]:
    spec = requested_encoder_specs()[encoder_name]
    records, coco, split_source = build_records(data_root, seed)
    masks_by_image = build_mask_by_image(coco)
    eval_mask_size = int(spec.image_size) * pixel_mask_scale
    val_dataset = PixelTileDataset(records, masks_by_image, "val", spec.image_size, spec.mean, spec.std, mask_size=eval_mask_size)
    test_dataset = PixelTileDataset(records, masks_by_image, "test", spec.image_size, spec.mean, spec.std, mask_size=eval_mask_size)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_pixel_images)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_pixel_images)
    return val_loader, test_loader, {
        "split_source": split_source,
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "eval_mask_size": eval_mask_size,
        "pixel_mask_scale": pixel_mask_scale,
    }


def feature_loaders(
    cache: dict[str, Any],
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    val_loader = DataLoader(FeatureDataset(cache, "val"), batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate_features)
    test_loader = DataLoader(FeatureDataset(cache, "test"), batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=_collate_features)
    return val_loader, test_loader


def with_scaled_pixel_masks(cache: dict[str, Any], data_root: Path, seed: int, mask_size: int) -> dict[str, Any]:
    if tuple(cache.get("mask_size", [])) == (mask_size, mask_size):
        return cache
    records, coco, _ = build_records(data_root, seed)
    records_by_name = {record.file_name: record for record in records}
    masks_by_image = build_mask_by_image(coco)
    scaled = dict(cache)
    scaled["pixel_masks"] = torch.stack(
        [
            resize_mask(masks_by_image[records_by_name[file_name].image_id], (mask_size, mask_size))
            for file_name in cache["file_names"]
        ]
    )
    scaled["mask_size"] = [mask_size, mask_size]
    return scaled


def resize_heatmaps(heatmaps: torch.Tensor, target_size: tuple[int, int]) -> torch.Tensor:
    if tuple(heatmaps.shape[-2:]) == target_size:
        return heatmaps.float()
    return F.interpolate(heatmaps[:, None].float(), size=target_size, mode="bilinear", align_corners=False)[:, 0]


def pixel_iou_metrics(heatmaps: torch.Tensor, masks: torch.Tensor, labels: torch.Tensor, thresholds: list[float]) -> dict[str, float]:
    target_size = tuple(int(value) for value in masks.shape[-2:])
    resized = resize_heatmaps(heatmaps, target_size)
    metrics = threshold_iou(resized, masks, labels, thresholds)
    threshold, iou = best_threshold(metrics, prefix="iou_pos")
    metrics["best_threshold"] = threshold
    metrics["best_iou_pos"] = iou
    return metrics


@torch.inference_mode()
def evaluate_mil_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    grid_size: tuple[int, int],
    thresholds: list[float],
) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    heatmaps: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    labels_out: list[torch.Tensor] = []
    for batch in loader:
        features = batch["features"].to(device)
        labels = batch["label"].to(device)
        output = model(features)
        logits = output["logits"]
        total_loss += float(criterion(logits, labels).detach().cpu()) * labels.numel()
        total_correct += int((logits.argmax(dim=1) == labels).sum().detach().cpu())
        total += labels.numel()
        heatmaps.append(output["attention"].detach().cpu().reshape(-1, *grid_size))
        masks.append(batch["pixel_mask"].detach().cpu())
        labels_out.append(batch["label"].detach().cpu())
    metrics = {"loss": total_loss / total, "acc": total_correct / total}
    metrics.update(pixel_iou_metrics(torch.cat(heatmaps), torch.cat(masks), torch.cat(labels_out), thresholds))
    return metrics


@torch.inference_mode()
def evaluate_mil_images(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    grid_size: tuple[int, int],
    thresholds: list[float],
) -> dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total = 0
    heatmaps: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    labels_out: list[torch.Tensor] = []
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        output = model(images)
        logits = output["logits"]
        total_loss += float(criterion(logits, labels).detach().cpu()) * labels.numel()
        total_correct += int((logits.argmax(dim=1) == labels).sum().detach().cpu())
        total += labels.numel()
        heatmaps.append(output["attention"].detach().cpu().reshape(-1, *grid_size))
        masks.append(batch["pixel_mask"].detach().cpu())
        labels_out.append(batch["label"].detach().cpu())
    metrics = {"loss": total_loss / total, "acc": total_correct / total}
    metrics.update(pixel_iou_metrics(torch.cat(heatmaps), torch.cat(masks), torch.cat(labels_out), thresholds))
    return metrics


@torch.inference_mode()
def evaluate_seg_features(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: list[float],
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total = 0
    heatmaps: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    labels_out: list[torch.Tensor] = []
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
        resized_logits = resize_heatmaps(logits.detach(), tuple(int(value) for value in pixel_masks.shape[-2:])).to(device)
        loss = segmentation_loss(resized_logits, pixel_masks, bce_weight=1.0, dice_weight=1.0)
        probs = torch.sigmoid(resized_logits)
        batch_size = pixel_masks.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        total_acc += float(((probs >= 0.5) == pixel_masks.bool()).float().mean().detach().cpu()) * batch_size
        total += batch_size
        heatmaps.append(probs.detach().cpu())
        masks.append(pixel_masks.detach().cpu())
        labels_out.append(batch["label"].detach().cpu())
    metrics = {"loss": total_loss / total, "pixel_acc": total_acc / total}
    metrics.update(pixel_iou_metrics(torch.cat(heatmaps), torch.cat(masks), torch.cat(labels_out), thresholds))
    return metrics


def load_feature_cache(root: Path, summary_path: Path, row: dict[str, Any], data_root: Path) -> tuple[dict[str, Any], Path]:
    cache_path = find_feature_cache(root, summary_path, row)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    split_seed = int(row.get("split_seed", DEFAULT_SPLIT_SEED))
    cache = ensure_pixel_masks_in_cache(cache, data_root, split_seed, cache_path=None)
    return cache, cache_path


def build_legacy_or_current_seg_head(row: dict[str, Any], cache: dict[str, Any], checkpoint: Path) -> nn.Module:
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
    if head_name == "dpt" and any(key.startswith("token_proj.") for key in state):
        model = LegacyDPTSegHead(input_dim=input_dim, grid_size=grid_size)
    else:
        output_size = tuple(cache.get("mask_size", [int(row["img_size"]), int(row["img_size"])]))
        if head_name == "patchseg":
            output_size = grid_size
        model = build_seg_head(
            head_name,
            input_dim=input_dim,
            grid_size=grid_size,
            output_size=output_size,
            dpt_readout_type=str(cache.get("dpt_readout_type", "project")),
        )
    model.load_state_dict(state, strict=True)
    return model


def old_val_selected_iou(row: dict[str, Any]) -> float | None:
    try:
        threshold = float(row["best_val"]["best_threshold"])
        return float(row["test"][f"iou_pos@{threshold:.2f}"])
    except (KeyError, TypeError, ValueError):
        return None


def val_selected_iou(test_metrics: dict[str, float], val_metrics: dict[str, float]) -> float:
    threshold = float(val_metrics["best_threshold"])
    return float(test_metrics[f"iou_pos@{threshold:.2f}"])


def result_record(
    root: Path,
    summary_path: Path,
    row: dict[str, Any],
    group: str,
    checkpoint: Path,
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
    cache_path: Path | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    metadata = metadata or {}
    old_selected = old_val_selected_iou(row)
    pixel_selected = val_selected_iou(test_metrics, val_metrics)
    record = {
        "source": source_label(summary_path, root),
        "group": group,
        "method_id": method_id(row, group),
        "method": method_label(row, group),
        "encoder": row["encoder"],
        "model": row["model"],
        "tuning": row.get("tuning", "seg_label" if group == "upperbound" else "frozen"),
        "seed": int(row["seed"]),
        "checkpoint": str(checkpoint),
        "feature_cache": str(cache_path) if cache_path else "",
        "img_size": int(row.get("img_size", metadata.get("img_size", 0))),
        "eval_mask_size": int(metadata.get("eval_mask_size", row.get("img_size", 0))),
        "pixel_mask_scale": int(metadata.get("pixel_mask_scale", 1)),
        "grid_size": row.get("grid_size", metadata.get("grid_size", "")),
        "val_best_iou_pos": float(val_metrics["best_iou_pos"]),
        "val_best_threshold": float(val_metrics["best_threshold"]),
        "test_best_iou_pos": float(test_metrics["best_iou_pos"]),
        "test_best_threshold": float(test_metrics["best_threshold"]),
        "test_val_selected_iou_pos": pixel_selected,
        "test_val_selected_threshold": float(val_metrics["best_threshold"]),
        "old_test_val_selected_iou_pos": old_selected if old_selected is not None else "",
        "delta_pixel_minus_old_val_selected": (pixel_selected - old_selected) if old_selected is not None else "",
        "test_acc": float(test_metrics.get("acc", test_metrics.get("pixel_acc", math.nan))),
        "val_size": int(metadata.get("val_size", row.get("val_size", 0))),
        "test_size": int(metadata.get("test_size", row.get("test_size", 0))),
        "eval_basis": "pixel_mask",
        "heatmap_resize": "bilinear_to_pixel_mask",
        "threshold_protocol": "validation_positive_iou_selected",
    }
    for split_name, metrics in (("val", val_metrics), ("test", test_metrics)):
        for key, value in sorted(metrics.items()):
            if key.startswith("iou_pos@") or key.startswith("iou_all@"):
                record[f"{split_name}_{key}"] = float(value)
    return record


def evaluate_one(
    root: Path,
    data_root: Path,
    summary_path: Path,
    row: dict[str, Any],
    group: str,
    checkpoint: Path,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    thresholds: list[float],
    pixel_mask_scale: int,
) -> dict[str, Any]:
    seed_everything(int(row["seed"]))
    split_seed = int(row.get("split_seed", DEFAULT_SPLIT_SEED))
    if group == "frozen":
        cache, cache_path = load_feature_cache(root, summary_path, row, data_root)
        eval_mask_size = int(cache["img_size"]) * pixel_mask_scale
        cache = with_scaled_pixel_masks(cache, data_root, split_seed, eval_mask_size)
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
        val_metrics = evaluate_mil_features(model, val_loader, device, grid_size, thresholds)
        test_metrics = evaluate_mil_features(model, test_loader, device, grid_size, thresholds)
        return result_record(
            root,
            summary_path,
            row,
            group,
            checkpoint,
            val_metrics,
            test_metrics,
            cache_path=cache_path,
            metadata={"eval_mask_size": eval_mask_size, "pixel_mask_scale": pixel_mask_scale},
        )

    if group == "finetune":
        val_loader, test_loader, metadata = pixel_loaders_for_finetune(
            data_root,
            row["encoder"],
            split_seed,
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
        metadata.update(model_meta)
        metadata["grid_size"] = grid_size_for_encoder(row["encoder"])
        metadata["img_size"] = int(requested_encoder_specs()[row["encoder"]].image_size)
        val_metrics = evaluate_mil_images(model, val_loader, device, metadata["grid_size"], thresholds)
        test_metrics = evaluate_mil_images(model, test_loader, device, metadata["grid_size"], thresholds)
        return result_record(root, summary_path, row, group, checkpoint, val_metrics, test_metrics, metadata=metadata)

    if row.get("tuning", "frozen") != "frozen":
        from .train_upperbound import configure_online_model

        val_loader, test_loader, metadata = pixel_loaders_for_finetune(
            data_root, row["encoder"], split_seed, batch_size, num_workers, pixel_mask_scale
        )
        spec = requested_encoder_specs()[row["encoder"]]
        model_metadata = {
            "grid_size": (spec.image_size // spec.patch_size, spec.image_size // spec.patch_size),
            "mask_size": (spec.image_size, spec.image_size),
        }
        model, model_meta = configure_online_model(
            row["encoder"], row["model"], row["tuning"], model_metadata, device
        )
        load_adapter_state_dict(model, load_adapter_checkpoint(checkpoint))
        metadata.update(model_meta)
        val_metrics = evaluate_seg_features(model, val_loader, device, thresholds)
        test_metrics = evaluate_seg_features(model, test_loader, device, thresholds)
        return result_record(root, summary_path, row, group, checkpoint, val_metrics, test_metrics, metadata=metadata)

    cache, cache_path = load_feature_cache(root, summary_path, row, data_root)
    eval_mask_size = int(cache["img_size"]) * pixel_mask_scale
    cache = with_scaled_pixel_masks(cache, data_root, split_seed, eval_mask_size)
    val_loader, test_loader = feature_loaders(cache, batch_size, num_workers)
    model = build_legacy_or_current_seg_head(row, cache, checkpoint)
    model.to(device)
    val_metrics = evaluate_seg_features(model, val_loader, device, thresholds)
    test_metrics = evaluate_seg_features(model, test_loader, device, thresholds)
    return result_record(
        root,
        summary_path,
        row,
        group,
        checkpoint,
        val_metrics,
        test_metrics,
        cache_path=cache_path,
        metadata={"eval_mask_size": eval_mask_size, "pixel_mask_scale": pixel_mask_scale},
    )


def clear_device_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def collect_runs(root: Path, summary_paths: Iterable[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    runs: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for summary_path in summary_paths:
        for row in load_json(summary_path):
            group = group_for(summary_path, row)
            run_dir = run_dir_for(summary_path, row, group)
            checkpoint = checkpoint_for(run_dir, group)
            item = {"summary_path": summary_path, "row": row, "group": group, "run_dir": run_dir, "checkpoint": checkpoint}
            if not checkpoint.exists():
                skipped.append(
                    {
                        "source": source_label(summary_path, root),
                        "group": group,
                        "encoder": row.get("encoder", ""),
                        "model": row.get("model", ""),
                        "tuning": row.get("tuning", ""),
                        "seed": row.get("seed", ""),
                        "run_dir": str(run_dir),
                        "reason": "missing_checkpoint",
                    }
                )
                continue
            runs.append(item)
    return runs, skipped


def summary_rows(rows: list[dict[str, Any]], predicate: Any | None = None) -> list[dict[str, Any]]:
    selected = [row for row in rows if predicate is None or predicate(row)]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in selected:
        grouped[row["method_id"]].append(row)
    output = []
    for method_rows in grouped.values():
        values = np.asarray([float(row["test_val_selected_iou_pos"]) for row in method_rows], dtype=np.float64)
        val_values = np.asarray([float(row["val_best_iou_pos"]) for row in method_rows], dtype=np.float64)
        thresholds = [float(row["test_val_selected_threshold"]) for row in method_rows]
        output.append(
            {
                "group": method_rows[0]["group"],
                "method_id": method_rows[0]["method_id"],
                "method": method_rows[0]["method"],
                "n": len(method_rows),
                "test_iou_mean": float(values.mean()),
                "test_iou_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "test_iou_min": float(values.min()),
                "test_iou_max": float(values.max()),
                "val_iou_mean": float(val_values.mean()),
                "val_iou_std": float(val_values.std(ddof=1)) if len(val_values) > 1 else 0.0,
                "test_threshold_mode": max(sorted(set(thresholds)), key=thresholds.count),
            }
        )
    output.sort(key=lambda row: row["test_iou_mean"], reverse=True)
    return output


def is_multiseed_tip(row: dict[str, Any]) -> bool:
    return (
        row["source"].startswith("outputs_multiseed/")
        and row["seed"] in SEED_ORDER
        and row["encoder"] == "tipsv2"
        and (
            row["group"] in {"frozen", "upperbound"}
            or (row["group"] == "finetune" and row["model"] == "abmil")
        )
        and "repeat" not in row["source"]
    )


def is_main_seed42(row: dict[str, Any]) -> bool:
    return row["seed"] == 42 and row["source"] in {
        "outputs/summary.json",
        "outputs_finetune/summary.json",
        "outputs_finetune_aug/summary.json",
        "outputs_upperbound/summary.json",
        "outputs_upperbound_dpt_mask/summary.json",
    }


def markdown_summary(rows: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> str:
    ranked = sorted(rows, key=lambda row: float(row["test_val_selected_iou_pos"]), reverse=True)
    multi = summary_rows(rows, is_multiseed_tip)
    lines = [
        "# Pixel-Mask IoU Re-Evaluation",
        "",
        "Metric: heatmaps/logits are resized to each model's GT `pixel_mask` size before thresholding; reported test IoU uses the threshold selected on validation positive IoU.",
        "",
        f"Evaluated runs: {len(rows)}",
        f"Skipped runs: {len(skipped)}",
        "",
        "## Top Seed-42/Main Runs",
        "",
        "| Rank | Source | Method | Test pixel IoU | Val threshold | Old val-selected IoU | Delta |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    main_rows = [row for row in ranked if is_main_seed42(row)][:20]
    for idx, row in enumerate(main_rows, start=1):
        old_value = row["old_test_val_selected_iou_pos"]
        delta = row["delta_pixel_minus_old_val_selected"]
        lines.append(
            f"| {idx} | `{row['source']}` | {row['method']} | {float(row['test_val_selected_iou_pos']):.4f} | "
            f"{float(row['test_val_selected_threshold']):.2f} | {fmt_optional(old_value)} | {fmt_optional(delta)} |"
        )
    if multi:
        lines.extend(
            [
                "",
                "## Multi-Seed TIPSv2 Summary",
                "",
                "| Method | n | Test pixel IoU mean | Std | Min | Max | Threshold mode |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in multi:
            lines.append(
                f"| {row['method']} | {row['n']} | {row['test_iou_mean']:.4f} | {row['test_iou_std']:.4f} | "
                f"{row['test_iou_min']:.4f} | {row['test_iou_max']:.4f} | {row['test_threshold_mode']:.2f} |"
            )
    if skipped:
        lines.extend(["", "## Skipped", "", "| Source | Run | Reason |", "| --- | --- | --- |"])
        for row in skipped[:40]:
            run = " / ".join(str(row.get(key, "")) for key in ("encoder", "model", "tuning", "seed") if row.get(key, "") != "")
            lines.append(f"| `{row['source']}` | {run} | {row['reason']} |")
        if len(skipped) > 40:
            lines.append(f"| ... | {len(skipped) - 40} more | see skipped_runs.csv |")
    return "\n".join(lines) + "\n"


def fmt_optional(value: Any) -> str:
    if value == "" or value is None:
        return ""
    return f"{float(value):.4f}"


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    out = ensure_dir(args.output_dir)
    device = device_from_arg(args.device)
    summary_paths = discover_summary_paths(root, args.summary)
    runs, skipped = collect_runs(root, summary_paths)
    if args.encoder_filter:
        allowed = set(args.encoder_filter)
        runs = [item for item in runs if item["row"].get("encoder") in allowed]
        skipped = [item for item in skipped if item.get("encoder") in allowed]
    if args.limit > 0:
        runs = runs[: args.limit]
    print(
        f"device={device} summaries={len(summary_paths)} runs={len(runs)} skipped={len(skipped)} "
        f"pixel_mask_scale={args.pixel_mask_scale}",
        flush=True,
    )

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for index, item in enumerate(runs, start=1):
        row = item["row"]
        label = f"{source_label(item['summary_path'], root)} :: {row['encoder']}/{row['model']}/{row.get('tuning', '')}/seed{row['seed']}"
        print(f"[{index}/{len(runs)}] {label}", flush=True)
        try:
            rows.append(
                evaluate_one(
                    root,
                    args.data_root,
                    item["summary_path"],
                    row,
                    item["group"],
                    item["checkpoint"],
                    args.batch_size,
                    args.num_workers,
                    device,
                    args.thresholds,
                    args.pixel_mask_scale,
                )
            )
        except Exception as exc:  # noqa: BLE001 - keep batch eval going and record the failed run.
            failures.append(
                {
                    "source": source_label(item["summary_path"], root),
                    "group": item["group"],
                    "encoder": row.get("encoder", ""),
                    "model": row.get("model", ""),
                    "tuning": row.get("tuning", ""),
                    "seed": row.get("seed", ""),
                    "checkpoint": str(item["checkpoint"]),
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"  failed: {type(exc).__name__}: {exc}", flush=True)
        finally:
            clear_device_cache(device)

    skipped_all = skipped + failures
    rows.sort(key=lambda row: (row["source"], row["group"], row["encoder"], row["model"], str(row["tuning"]), row["seed"]))
    ranked_rows = sorted(rows, key=lambda row: float(row["test_val_selected_iou_pos"]), reverse=True)
    multiseed_rows = sorted([row for row in rows if is_multiseed_tip(row)], key=lambda row: (row["seed"], row["group"], row["method_id"]))
    main_rows = sorted([row for row in rows if is_main_seed42(row)], key=lambda row: float(row["test_val_selected_iou_pos"]), reverse=True)

    write_json(out / "run_results.json", rows)
    write_csv(out / "run_results.csv", rows)
    write_csv(out / "ranked_run_results.csv", ranked_rows)
    write_csv(out / "main_seed42_report_test_metrics.csv", main_rows)
    write_csv(out / "multiseed_seed_results.csv", multiseed_rows)
    write_csv(out / "multiseed_seed_summary.csv", summary_rows(rows, is_multiseed_tip))
    write_csv(out / "skipped_runs.csv", skipped_all)
    write_json(out / "skipped_runs.json", skipped_all)
    (out / "summary.md").write_text(markdown_summary(rows, skipped_all), encoding="utf-8")

    print(f"wrote {out / 'run_results.csv'}", flush=True)
    print(f"wrote {out / 'ranked_run_results.csv'}", flush=True)
    print(f"wrote {out / 'main_seed42_report_test_metrics.csv'}", flush=True)
    print(f"wrote {out / 'multiseed_seed_summary.csv'}", flush=True)
    print(f"wrote {out / 'summary.md'}", flush=True)
    print(f"evaluated={len(rows)} skipped_or_failed={len(skipped_all)}", flush=True)


if __name__ == "__main__":
    main()
