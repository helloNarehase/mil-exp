from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from .data import DEFAULT_SPLIT_SEED, FeatureDataset
from .encoders import available_encoders
from .metrics import best_threshold, threshold_iou
from .models import DPT_IMPLEMENTATION_VERSION, build_seg_head
from .train import (
    DPT_FEATURE_CACHE_VERSION,
    _collate_features,
    extract_or_load_dpt_features,
    extract_or_load_features,
)
from .utils import auto_device, ensure_dir, merge_json_results, project_root, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised dense-mask upper-bound heads.")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--feature-dir", type=Path, default=project_root() / "outputs")
    parser.add_argument("--output-dir", type=Path, default=project_root() / "outputs_upperbound")
    parser.add_argument("--encoders", nargs="+", default=["eupe_vitb16", "dinov3", "tipsv2", "pe-core", "pe-lang", "clip", "siglip"])
    parser.add_argument("--heads", nargs="+", default=["dpt"], choices=["patchseg", "dpt"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="Fixed seed used only for the stratified train/val/test split.",
    )
    parser.add_argument("--img-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--feature-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--cache-only", action="store_true", help="Prepare DPT intermediate caches and exit.")
    parser.add_argument("--skip-completed", action="store_true", help="Reuse compatible completed runs.")
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine", "step"])
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    )
    return parser.parse_args()


def feature_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        data_root=args.data_root,
        output_dir=args.feature_dir,
        img_size=args.img_size,
        seed=args.seed,
        split_seed=args.split_seed,
        force_cache=args.force_cache,
        feature_batch_size=args.feature_batch_size,
        num_workers=args.num_workers,
    )


def segmentation_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    bce_weight: float,
    dice_weight: float,
) -> torch.Tensor:
    target = masks.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, probs.ndim))
    intersection = (probs * target).sum(dim=dims)
    denom = probs.sum(dim=dims) + target.sum(dim=dims)
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denom + 1.0)).mean()
    return bce_weight * bce + dice_weight * dice


def pixel_accuracy(logits: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5) -> float:
    pred = torch.sigmoid(logits) >= threshold
    return float((pred == masks.bool()).float().mean().detach().cpu().item())


def target_key_for_head(head_name: str) -> str:
    return "pixel_mask" if head_name == "dpt" else "mask"


def target_mask(batch: dict[str, object], key: str) -> torch.Tensor:
    if key not in batch:
        raise RuntimeError(f"Feature cache does not contain '{key}'. Rebuild or upgrade the feature cache first.")
    return batch[key]


def forward_segmentation_model(
    model: nn.Module,
    batch: dict[str, object],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    features = batch["features"].to(device)
    if "class_tokens" in batch:
        return model(features, batch["class_tokens"].to(device))
    return model(features)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    bce_weight: float,
    dice_weight: float,
    target_key: str,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total = 0
    for batch in loader:
        masks = target_mask(batch, target_key).to(device)
        optimizer.zero_grad(set_to_none=True)
        output = forward_segmentation_model(model, batch, device)
        logits = output["seg_logits"]
        loss = segmentation_loss(logits, masks, bce_weight=bce_weight, dice_weight=dice_weight)
        loss.backward()
        optimizer.step()
        batch_size = masks.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        total_acc += pixel_accuracy(logits.detach(), masks) * batch_size
        total += batch_size
    return {"loss": total_loss / total, "pixel_acc": total_acc / total}


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    thresholds: list[float],
    bce_weight: float,
    dice_weight: float,
    target_key: str,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total = 0
    all_heatmaps: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_pixel_masks: list[torch.Tensor] = []
    for batch in loader:
        masks = target_mask(batch, target_key).to(device)
        output = forward_segmentation_model(model, batch, device)
        logits = output["seg_logits"]
        loss = segmentation_loss(logits, masks, bce_weight=bce_weight, dice_weight=dice_weight)
        batch_size = masks.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        total_acc += pixel_accuracy(logits, masks) * batch_size
        total += batch_size
        all_heatmaps.append(torch.sigmoid(logits).detach().cpu())
        all_masks.append(target_mask(batch, target_key).detach().cpu())
        all_labels.append(batch["label"].detach().cpu())
        if "pixel_mask" in batch:
            all_pixel_masks.append(batch["pixel_mask"].detach().cpu())

    metrics = {
        "loss": total_loss / total,
        "pixel_acc": total_acc / total,
    }
    metrics.update(
        threshold_iou(
            torch.cat(all_heatmaps, dim=0),
            torch.cat(all_masks, dim=0),
            torch.cat(all_labels, dim=0),
            thresholds,
        )
    )
    threshold, iou = best_threshold(metrics, prefix="iou_pos")
    metrics["best_threshold"] = threshold
    metrics["best_iou_pos"] = iou

    if all_pixel_masks:
        pixel_masks = torch.cat(all_pixel_masks, dim=0)
        heatmaps = torch.cat(all_heatmaps, dim=0)
        if heatmaps.shape[1:] != pixel_masks.shape[1:]:
            heatmaps_4d = heatmaps.unsqueeze(1)
            upscaled = F.interpolate(
                heatmaps_4d,
                size=pixel_masks.shape[1:],
                mode="bilinear",
                align_corners=False
            ).squeeze(1)
        else:
            upscaled = heatmaps
        pixel_metrics = threshold_iou(
            upscaled,
            pixel_masks,
            torch.cat(all_labels, dim=0),
            thresholds,
        )
        metrics.update({f"pix_{key}": value for key, value in pixel_metrics.items()})
        pix_threshold, pix_iou = best_threshold(metrics, prefix="pix_iou_pos")
        metrics["best_pix_threshold"] = pix_threshold
        metrics["best_pix_iou_pos"] = pix_iou

    return metrics


def load_completed_upperbound_result(
    run_dir: Path,
    head_name: str,
    cache: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    metrics_path = run_dir / "metrics.json"
    checkpoint_path = run_dir / "best_seg_head.pt"
    if not metrics_path.exists() or not checkpoint_path.exists():
        return None
    try:
        result = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    expected = {
        "seed": args.seed,
        "split_seed": args.split_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "scheduler": args.scheduler,
        "head": head_name,
    }
    if any(result.get(key) != value for key, value in expected.items()):
        return None
    if head_name == "dpt":
        dpt_expected = {
            "dpt_implementation_version": DPT_IMPLEMENTATION_VERSION,
            "dpt_feature_cache_version": cache.get("dpt_feature_cache_version"),
            "dpt_intermediate_layers": cache.get("dpt_intermediate_layers"),
            "dpt_readout_type": cache.get("dpt_readout_type"),
        }
        if any(result.get(key) != value for key, value in dpt_expected.items()):
            return None
    return result


def run_experiment(
    encoder_name: str,
    head_name: str,
    cache: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    seed_everything(args.seed)
    run_dir = ensure_dir(args.output_dir / "runs" / f"{encoder_name}_{head_name}_seed{args.seed}")
    if args.skip_completed:
        completed = load_completed_upperbound_result(run_dir, head_name, cache, args)
        if completed is not None:
            print(f"skip completed {run_dir.name}", flush=True)
            return completed

    train_dataset = FeatureDataset(cache, "train", device=device)
    val_dataset = FeatureDataset(cache, "val", device=device)
    test_dataset = FeatureDataset(cache, "test", device=device)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        collate_fn=_collate_features,
    )
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate_features)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate_features)

    grid_size = tuple(cache["grid_size"])
    target_key = target_key_for_head(head_name)
    mask_size = tuple(cache.get("mask_size", cache["grid_size"]))
    output_size = mask_size if head_name == "dpt" else grid_size
    model = build_seg_head(
        head_name,
        input_dim=int(cache["feature_dim"]),
        grid_size=grid_size,
        output_size=output_size,
        dpt_readout_type=str(cache.get("dpt_readout_type", "project")),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, args.epochs // 3), gamma=0.1)

    history: list[dict[str, Any]] = []
    best_val = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(model, train_loader, optimizer, device, args.bce_weight, args.dice_weight, target_key)
        val_metrics = evaluate(model, val_loader, device, args.thresholds, args.bce_weight, args.dice_weight, target_key)

        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_metrics["loss"],
            "train_pixel_acc": train_metrics["pixel_acc"],
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        if val_metrics["best_iou_pos"] > best_val:
            best_val = val_metrics["best_iou_pos"]
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        pix_info = ""
        if "best_pix_iou_pos" in val_metrics:
            pix_info = f" val_pix_iou_pos={val_metrics['best_pix_iou_pos']:.3f}@{val_metrics['best_pix_threshold']:.2f}"

        print(
            f"{encoder_name}/{head_name} epoch {epoch:02d}: "
            f"lr={current_lr:.2e} "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_pixel_acc={val_metrics['pixel_acc']:.3f} val_iou_pos={val_metrics['best_iou_pos']:.3f}@{val_metrics['best_threshold']:.2f}"
            f"{pix_info}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_loader, device, args.thresholds, args.bce_weight, args.dice_weight, target_key)
    test_metrics = evaluate(model, test_loader, device, args.thresholds, args.bce_weight, args.dice_weight, target_key)
    result = {
        "encoder": encoder_name,
        "model": head_name,
        "head": head_name,
        "supervision": "pixel_segmentation_mask" if head_name == "dpt" else "patch_segmentation_mask",
        "mask_target": target_key,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "effective_batch_size": args.batch_size,
        "optimizer": "AdamW",
        "scheduler": args.scheduler,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "bce_weight": args.bce_weight,
        "dice_weight": args.dice_weight,
        "split_source": cache["split_source"],
        "img_size": cache["img_size"],
        "grid_size": list(cache["grid_size"]),
        "mask_size": list(output_size),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "feature_dim": int(cache["feature_dim"]),
        "dpt_implementation_version": DPT_IMPLEMENTATION_VERSION if head_name == "dpt" else None,
        "dpt_feature_cache_version": cache.get("dpt_feature_cache_version") if head_name == "dpt" else None,
        "dpt_intermediate_layers": cache.get("dpt_intermediate_layers") if head_name == "dpt" else None,
        "dpt_readout_type": cache.get("dpt_readout_type") if head_name == "dpt" else None,
        "best_val": val_metrics,
        "test": test_metrics,
        "history": history,
    }

    torch.save(best_state, run_dir / "best_seg_head.pt")
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    return result


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = auto_device()
    ensure_dir(args.output_dir)
    local_encoders = available_encoders()
    missing = [name for name in args.encoders if name not in local_encoders]
    if missing:
        raise RuntimeError(f"Requested encoders are not available locally: {missing}")
    print(
        f"device={device} encoders={','.join(args.encoders)} heads={','.join(args.heads)} "
        f"epochs={args.epochs} seed={args.seed} supervision=dense_mask_for_dpt",
        flush=True,
    )

    feature_loader_args = feature_args(args)
    if args.cache_only:
        if "dpt" not in args.heads:
            raise ValueError("--cache-only currently prepares DPT caches and requires --heads dpt.")
        for encoder_name in args.encoders:
            cache = extract_or_load_dpt_features(encoder_name, feature_loader_args, device)
            print(
                f"dpt_features={encoder_name} samples={len(cache['file_names'])} "
                f"layers={cache['dpt_intermediate_layers']} grid={tuple(cache['grid_size'])} "
                f"version={DPT_FEATURE_CACHE_VERSION}",
                flush=True,
            )
        return

    results: list[dict[str, Any]] = []
    for encoder_name in args.encoders:
        for head_name in args.heads:
            if head_name == "dpt":
                cache = extract_or_load_dpt_features(encoder_name, feature_loader_args, device)
            else:
                cache = extract_or_load_features(encoder_name, feature_loader_args, device)
            print(
                f"features={encoder_name} head={head_name} samples={len(cache['file_names'])} "
                f"grid={tuple(cache['grid_size'])} split_source={cache['split_source']}",
                flush=True,
            )
            results.append(run_experiment(encoder_name, head_name, cache, args, device))

    summary_path = args.output_dir / "summary.json"
    merge_json_results(summary_path, results)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
