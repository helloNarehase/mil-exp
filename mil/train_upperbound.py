from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import (
    DEFAULT_SPLIT_SEED,
    AugmentationConfig,
    FeatureDataset,
    TileMILDataset,
    build_mask_by_image,
    build_records,
    data_loader_generator,
    seed_data_worker,
)
from .encoders import available_encoders, requested_encoder_specs
from .encoder_adapters import FrozenEncoder, build_encoder_adapter
from .lora import trainable_parameter_count
from .heads import DPT_IMPLEMENTATION_VERSION, build_seg_head
from .tasks import SegmentationTask, segmentation_loss_components
from .trainer import ExperimentModel, OptimizerConfig, Trainer
from .train import (
    DPT_FEATURE_CACHE_VERSION,
    _collate_features,
    extract_or_load_dpt_features,
    extract_or_load_features,
)
from .utils import (
    REPRODUCIBILITY_VERSION,
    auto_device,
    ensure_dir,
    merge_json_results,
    project_root,
    reproducibility_metadata,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised dense-mask upper-bound heads.")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--feature-dir", type=Path, default=project_root() / "outputs")
    parser.add_argument("--output-dir", type=Path, default=project_root() / "outputs_upperbound")
    parser.add_argument("--encoders", nargs="+", default=["eupe_vitb16", "dinov3", "tipsv2", "pe-core", "pe-lang", "clip", "siglip"])
    parser.add_argument("--heads", nargs="+", default=["dpt"], choices=["patchseg", "dpt"])
    parser.add_argument("--tuning", nargs="+", default=["frozen"], choices=["frozen", "lora4", "lora8"])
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
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--augment-train", action="store_true", help="Apply spatial and color augmentation to online LoRA UB runs.")
    parser.add_argument("--augment-color-jitter-strength", type=float, default=0.2)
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
    total, _, _ = segmentation_loss_components(logits, masks, bce_weight, dice_weight)
    return total


def target_key_for_head(head_name: str) -> str:
    return "pixel_mask" if head_name == "dpt" else "mask"


def _collate_images(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "pixel_mask": torch.stack([item["pixel_mask"] for item in batch]),
        "file_name": [item["file_name"] for item in batch],
    }


def build_online_loaders(
    encoder_name: str,
    args: argparse.Namespace,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]]:
    spec = requested_encoder_specs()[encoder_name]
    records, coco, split_source = build_records(args.data_root, args.split_seed)
    masks_by_image = build_mask_by_image(coco)
    grid_size = (spec.image_size // spec.patch_size, spec.image_size // spec.patch_size)
    augmentation = AugmentationConfig(
        enabled=args.augment_train,
        color_jitter_strength=args.augment_color_jitter_strength,
    )
    datasets = {
        split: TileMILDataset(
            records=records,
            masks_by_image=masks_by_image,
            split=split,
            img_size=spec.image_size,
            mean=spec.mean,
            std=spec.std,
            grid_size=grid_size,
            augment_config=augmentation if split == "train" else AugmentationConfig(),
        )
        for split in ("train", "val", "test")
    }
    generator = data_loader_generator(args.seed, 0)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        worker_init_fn=seed_data_worker,
        collate_fn=_collate_images,
    )
    val_loader = DataLoader(
        datasets["val"], batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, worker_init_fn=seed_data_worker,
        generator=data_loader_generator(args.seed, 1), collate_fn=_collate_images,
    )
    test_loader = DataLoader(
        datasets["test"], batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, worker_init_fn=seed_data_worker,
        generator=data_loader_generator(args.seed, 2), collate_fn=_collate_images,
    )
    metadata = {
        "split_source": split_source,
        "img_size": spec.image_size,
        "grid_size": grid_size,
        "mask_size": (spec.image_size, spec.image_size),
        "feature_dim": spec.feature_dim,
        "dpt_intermediate_layers": list(spec.dpt_intermediate_layers),
        "dpt_readout_type": spec.dpt_readout_type,
        "train_size": len(datasets["train"]),
        "val_size": len(datasets["val"]),
        "test_size": len(datasets["test"]),
        "train_augmentation": augmentation.as_dict(),
    }
    return train_loader, val_loader, test_loader, metadata


def configure_online_model(
    encoder_name: str,
    head_name: str,
    tuning: str,
    metadata: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    encoder = build_encoder_adapter(encoder_name, tuning)
    if encoder.spec is None:
        raise RuntimeError("Online encoder strategy is missing its encoder specification.")
    spec = encoder.spec
    head = build_seg_head(
        head_name,
        input_dim=spec.feature_dim,
        grid_size=tuple(metadata["grid_size"]),
        output_size=tuple(metadata["mask_size"]) if head_name == "dpt" else tuple(metadata["grid_size"]),
        dpt_readout_type=spec.dpt_readout_type,
    )
    model = ExperimentModel(encoder, head).to(device)
    return model, online_model_metadata(model)


def online_model_metadata(model: ExperimentModel) -> dict[str, Any]:
    encoder_trainable, encoder_total = trainable_parameter_count(model.encoder)
    head_trainable, head_total = trainable_parameter_count(model.head)
    return {
        "lora_rank": model.encoder.metadata()["lora_rank"],
        "lora_linear_layers": model.encoder.metadata()["lora_linear_layers"],
        "encoder_trainable_params": encoder_trainable,
        "encoder_total_params": encoder_total,
        "head_trainable_params": head_trainable,
        "head_total_params": head_total,
    }


def load_completed_upperbound_result(
    run_dir: Path,
    head_name: str,
    tuning: str,
    metadata: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    metrics_path = run_dir / "metrics.json"
    checkpoint_path = run_dir / "checkpoint_index.json"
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
        "tuning": tuning,
        "lr": args.lr,
        "lora_lr": args.lora_lr if tuning != "frozen" else None,
        "weight_decay": args.weight_decay,
        "bce_weight": args.bce_weight,
        "dice_weight": args.dice_weight,
    }
    if any(result.get(key) != value for key, value in expected.items()):
        return None
    if head_name == "dpt":
        dpt_expected = {
            "dpt_implementation_version": DPT_IMPLEMENTATION_VERSION,
            "dpt_feature_cache_version": metadata.get("dpt_feature_cache_version") if tuning == "frozen" else None,
            "dpt_intermediate_layers": metadata.get("dpt_intermediate_layers"),
            "dpt_readout_type": metadata.get("dpt_readout_type"),
        }
        if any(result.get(key) != value for key, value in dpt_expected.items()):
            return None
    if result.get("reproducibility_version") != REPRODUCIBILITY_VERSION:
        return None
    return result


def run_experiment(
    encoder_name: str,
    head_name: str,
    tuning: str,
    args: argparse.Namespace,
    device: torch.device,
    cache: dict[str, Any] | None = None,
    online_loaders: tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    seed_everything(args.seed)
    run_dir = ensure_dir(args.output_dir / "runs" / f"{encoder_name}_{head_name}_{tuning}_seed{args.seed}")

    if tuning == "frozen":
        if cache is None:
            raise ValueError("Frozen upper-bound runs require a feature cache.")
        train_dataset = FeatureDataset(cache, "train", device=device)
        val_dataset = FeatureDataset(cache, "val", device=device)
        test_dataset = FeatureDataset(cache, "test", device=device)
        generator = data_loader_generator(args.seed, 0)
        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
            num_workers=args.num_workers, worker_init_fn=seed_data_worker, collate_fn=_collate_features,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, worker_init_fn=seed_data_worker,
            generator=data_loader_generator(args.seed, 1), collate_fn=_collate_features,
        )
        test_loader = DataLoader(
            test_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, worker_init_fn=seed_data_worker,
            generator=data_loader_generator(args.seed, 2), collate_fn=_collate_features,
        )
        metadata = {
            "split_source": cache["split_source"],
            "img_size": int(cache["img_size"]),
            "grid_size": tuple(cache["grid_size"]),
            "mask_size": tuple(cache.get("mask_size", cache["grid_size"])),
            "feature_dim": int(cache["feature_dim"]),
            "dpt_feature_cache_version": cache.get("dpt_feature_cache_version"),
            "dpt_intermediate_layers": cache.get("dpt_intermediate_layers"),
            "dpt_readout_type": cache.get("dpt_readout_type", "project"),
            "train_size": len(train_dataset),
            "val_size": len(val_dataset),
            "test_size": len(test_dataset),
            "train_augmentation": AugmentationConfig().as_dict(),
        }
        output_size = metadata["mask_size"] if head_name == "dpt" else metadata["grid_size"]
        encoder_factory = FrozenEncoder.cached
    else:
        if online_loaders is None:
            raise ValueError("LoRA upper-bound runs require online image loaders.")
        train_loader, val_loader, test_loader, metadata = online_loaders
        if train_loader.generator is not None:
            train_loader.generator.manual_seed(args.seed)
        encoder_factory = lambda: build_encoder_adapter(encoder_name, tuning)
        output_size = metadata["mask_size"] if head_name == "dpt" else metadata["grid_size"]

    if args.skip_completed:
        completed = load_completed_upperbound_result(run_dir, head_name, tuning, metadata, args)
        if completed is not None:
            print(f"skip completed {run_dir.name}", flush=True)
            return completed
    target_key = target_key_for_head(head_name)
    trainer = Trainer(
        encoder_factory,
        lambda: build_seg_head(
            head_name,
            input_dim=int(metadata["feature_dim"]),
            grid_size=tuple(metadata["grid_size"]),
            output_size=tuple(output_size),
            dpt_readout_type=str(metadata["dpt_readout_type"]),
        ),
        seed=args.seed,
        device=device,
        task=SegmentationTask(target_key, args.thresholds, args.bce_weight, args.dice_weight),
        optimizer=OptimizerConfig(
            head_lr=args.lr,
            encoder_lr=args.lora_lr,
            weight_decay=args.weight_decay,
            scheduler=args.scheduler,
        ),
    )
    if tuning == "frozen":
        model_meta = {
            "lora_rank": None,
            "lora_linear_layers": 0,
            "encoder_trainable_params": 0,
            "head_trainable_params": sum(parameter.numel() for parameter in trainer.model.head.parameters()),
        }
    else:
        model_meta = online_model_metadata(trainer.model)

    def report_epoch(epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float], current_lr: float) -> None:

        pix_info = ""
        if "best_pix_iou_pos" in val_metrics:
            pix_info = f" val_pix_iou_pos={val_metrics['best_pix_iou_pos']:.3f}@{val_metrics['best_pix_threshold']:.2f}"

        print(
            f"{encoder_name}/{head_name}/{tuning} epoch {epoch:02d}: "
            f"lr={current_lr:.2e} "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_pixel_acc={val_metrics['pixel_acc']:.3f} val_iou_pos={val_metrics['best_iou_pos']:.3f}@{val_metrics['best_threshold']:.2f}"
            f"{pix_info}",
            flush=True,
        )
    fit = trainer.fit(
        train_loader,
        val_loader,
        test_loader,
        epochs=args.epochs,
        run_dir=run_dir,
        checkpoint_metadata={
            "encoder": encoder_name,
            "model": head_name,
            "regime": f"upperbound_{tuning}",
            "objective": "bce_dice",
            "lora_rank": model_meta["lora_rank"],
        },
        on_epoch=report_epoch,
    )
    result = {
        "encoder": encoder_name,
        "model": head_name,
        "head": head_name,
        "tuning": tuning,
        "training_regime": "frozen_feature" if tuning == "frozen" else "lora_backbone_adaptation",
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
        "lora_lr": args.lora_lr if tuning != "frozen" else None,
        "weight_decay": args.weight_decay,
        "bce_weight": args.bce_weight,
        "dice_weight": args.dice_weight,
        "split_source": metadata["split_source"],
        "img_size": metadata["img_size"],
        "grid_size": list(metadata["grid_size"]),
        "mask_size": list(output_size),
        "train_size": metadata["train_size"],
        "val_size": metadata["val_size"],
        "test_size": metadata["test_size"],
        "feature_dim": int(metadata["feature_dim"]),
        "dpt_implementation_version": DPT_IMPLEMENTATION_VERSION if head_name == "dpt" else None,
        "dpt_feature_cache_version": metadata.get("dpt_feature_cache_version") if head_name == "dpt" else None,
        "dpt_intermediate_layers": metadata.get("dpt_intermediate_layers") if head_name == "dpt" else None,
        "dpt_readout_type": metadata.get("dpt_readout_type") if head_name == "dpt" else None,
        "train_augmentation": metadata["train_augmentation"],
        **model_meta,
        "best_epoch": fit.best_epoch,
        "checkpoint_selection": fit.checkpoint_selection,
        "best_val": fit.best_validation,
        "test": fit.test,
        "history": fit.history,
        "reproducibility_version": REPRODUCIBILITY_VERSION,
        "reproducibility": reproducibility_metadata(args.seed, device),
    }

    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(fit.history[0].keys()))
        writer.writeheader()
        writer.writerows(fit.history)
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
        f"tuning={','.join(args.tuning)} epochs={args.epochs} seed={args.seed} supervision=dense_mask",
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
        online_loaders = build_online_loaders(encoder_name, args) if any(value != "frozen" for value in args.tuning) else None
        for head_name in args.heads:
            cache = None
            if "frozen" in args.tuning:
                if head_name == "dpt":
                    cache = extract_or_load_dpt_features(encoder_name, feature_loader_args, device)
                else:
                    cache = extract_or_load_features(encoder_name, feature_loader_args, device)
                print(
                    f"features={encoder_name} head={head_name} samples={len(cache['file_names'])} "
                    f"grid={tuple(cache['grid_size'])} split_source={cache['split_source']}",
                    flush=True,
                )
            for tuning in args.tuning:
                results.append(
                    run_experiment(
                        encoder_name,
                        head_name,
                        tuning,
                        args,
                        device,
                        cache=cache if tuning == "frozen" else None,
                        online_loaders=online_loaders if tuning != "frozen" else None,
                    )
                )

    summary_path = args.output_dir / "summary.json"
    merge_json_results(summary_path, results)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
