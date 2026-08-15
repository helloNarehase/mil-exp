from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from .checkpoints import adapter_state_dict, load_adapter_state_dict
from .data import (
    DEFAULT_SPLIT_SEED,
    AugmentationConfig,
    BalancedBatchSampler,
    TileMILDataset,
    build_mask_by_image,
    build_records,
    data_loader_generator,
    seed_data_worker,
)
from .encoders import available_encoders, requested_encoder_specs
from .encoder_adapters import build_encoder_adapter
from .lora import trainable_parameter_count
from .heads import build_head
from .projectors import (
    Projector,
    info_nce_version_for,
    is_direct_objective,
    sigreg_version_for,
)
from .tasks import MILTask
from .trainer import ExperimentModel, OptimizerConfig, Trainer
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
    parser = argparse.ArgumentParser(description="Train encoder-backed weak MIL models under frozen/full/LoRA tuning.")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--output-dir", type=Path, default=project_root() / "outputs_finetune")
    parser.add_argument("--encoders", nargs="+", default=["eupe_vitb16", "tipsv2", "dinov3"])
    parser.add_argument("--models", nargs="+", default=["abmil", "transmil"])
    parser.add_argument(
        "--tuning",
        nargs="+",
        default=["full", "lora4", "lora8"],
        choices=["frozen", "full", "lora4", "lora8"],
        help="Use frozen for no backbone fine-tuning (only the MIL head is trained).",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="Fixed seed used only for the stratified train/val/test split.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Number of micro-batches to accumulate before each optimizer step.")
    parser.add_argument(
        "--encoder-batch-size",
        action="append",
        default=[],
        metavar="ENCODER=SIZE",
        help="Override batch size for specific encoders, e.g. tipsv2=2. Can be passed multiple times.",
    )
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-checkpoints", action="store_true", help="Deprecated: adapter weights are saved for every epoch.")
    parser.add_argument("--skip-completed", action="store_true", help="Reuse completed run metrics instead of retraining.")
    parser.add_argument("--augment-train", action="store_true", help="Apply train-time rotation, flip, and color distortion.")
    parser.add_argument("--augment-color-jitter-strength", type=float, default=0.2)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine", "step"])
    parser.add_argument(
        "--objective",
        nargs="+",
        choices=["none", "nce", "nec", "nce_balanced", "lejepa", "nce_direct", "lejepa_direct"],
        default=["none"],
        help="Sweep projected/direct NCE and LeJEPA/SIGReg variants.",
    )
    parser.add_argument("--objective-weight", type=float, default=0.1, help="Weight for the selected auxiliary objective.")
    parser.add_argument(
        "--info-nce-weight",
        "--info-nec-weight",
        dest="info_nce_weight",
        type=float,
        default=None,
        help="Deprecated alias for --objective nec --objective-weight.",
    )
    parser.add_argument("--info-nce-temp", "--info-nec-temp", dest="info_nce_temp", type=float, default=0.07)
    parser.add_argument("--info-nce-top-k-percent", "--info-nec-top-k-percent", dest="info_nce_top_k_percent", type=float, default=0.1)
    parser.add_argument("--info-nce-negative-tokens", type=int, default=128)
    parser.add_argument("--info-nce-projection-dim", type=int, default=128)
    parser.add_argument("--lejepa-num-slices", type=int, default=128, help="Number of random slices for LeJEPA/SIGReg.")
    parser.add_argument("--lejepa-tokens-per-bag", type=int, default=128, help="Fixed patch-token budget per bag for LeJEPA/SIGReg.")
    parser.add_argument("--lejepa-t-max", type=float, default=3.0, help="Maximum integration point for LeJEPA/SIGReg.")
    parser.add_argument("--lejepa-n-points", type=int, default=17, help="Odd number of integration points for LeJEPA/SIGReg.")
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    )
    args = parser.parse_args()
    args.objectives = ["nce" if objective == "nec" else objective for objective in args.objective]
    args.objectives = list(dict.fromkeys(args.objectives))
    if args.info_nce_weight is not None:
        if args.info_nce_weight < 0.0:
            parser.error("--info-nce-weight must be >= 0.")
        if any(objective not in {"none", "nce"} for objective in args.objectives):
            parser.error("--info-nce-weight/--info-nec-weight can only be used with --objective none or nec.")
        args.objectives = ["nce"] if args.info_nce_weight > 0.0 else ["none"]
        args.objective_weight = args.info_nce_weight
    if args.objective_weight < 0.0:
        parser.error("--objective-weight must be >= 0.")
    if args.grad_accum_steps < 1:
        parser.error("--grad-accum-steps must be >= 1.")
    nce_enabled = any(objective.startswith("nce") for objective in args.objectives)
    if nce_enabled and args.objective_weight > 0.0 and args.info_nce_temp <= 0.0:
        parser.error("--info-nce-temp must be > 0 when NCE is enabled.")
    if nce_enabled and args.objective_weight > 0.0 and not 0.0 < args.info_nce_top_k_percent <= 1.0:
        parser.error("--info-nce-top-k-percent must be in (0, 1] when NCE is enabled.")
    if nce_enabled and args.objective_weight > 0.0 and args.info_nce_negative_tokens < 1:
        parser.error("--info-nce-negative-tokens must be >= 1 when NCE is enabled.")
    if nce_enabled and args.objective_weight > 0.0 and args.info_nce_projection_dim < 1:
        parser.error("--info-nce-projection-dim must be >= 1 when NCE is enabled.")
    lejepa_enabled = any(objective.startswith("lejepa") for objective in args.objectives)
    if lejepa_enabled and args.objective_weight > 0.0 and args.lejepa_num_slices <= 0:
        parser.error("--lejepa-num-slices must be > 0 when LeJEPA is enabled.")
    if "lejepa" in args.objectives and args.objective_weight > 0.0 and args.lejepa_tokens_per_bag <= 0:
        parser.error("--lejepa-tokens-per-bag must be > 0 when LeJEPA is enabled.")
    if lejepa_enabled and args.objective_weight > 0.0 and args.lejepa_t_max <= 0.0:
        parser.error("--lejepa-t-max must be > 0 when LeJEPA is enabled.")
    if lejepa_enabled and args.objective_weight > 0.0 and args.lejepa_n_points % 2 != 1:
        parser.error("--lejepa-n-points must be odd when LeJEPA is enabled.")
    args.encoder_batch_sizes = parse_encoder_batch_sizes(args.encoder_batch_size, parser)
    return args


def parse_encoder_batch_sizes(values: list[str], parser: argparse.ArgumentParser) -> dict[str, int]:
    overrides: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            parser.error("--encoder-batch-size must be formatted as ENCODER=SIZE.")
        encoder, raw_size = value.split("=", 1)
        try:
            size = int(raw_size)
        except ValueError:
            parser.error(f"Invalid batch size for --encoder-batch-size {value!r}.")
        if size < 1:
            parser.error("--encoder-batch-size values must be >= 1.")
        overrides[encoder] = size
    return overrides


def batch_size_for_encoder(args: argparse.Namespace, encoder_name: str) -> int:
    return args.encoder_batch_sizes.get(encoder_name, args.batch_size)


def _collate_images(batch: list[dict[str, object]]) -> dict[str, object]:
    output = {
        "image": torch.stack([item["image"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "file_name": [item["file_name"] for item in batch],
    }
    if "pixel_mask" in batch[0]:
        output["pixel_mask"] = torch.stack([item["pixel_mask"] for item in batch])
    return output


def grid_size_for_encoder(encoder_name: str) -> tuple[int, int]:
    spec = requested_encoder_specs()[encoder_name]
    side = spec.image_size // spec.patch_size
    return side, side


def build_loaders(
    encoder_name: str,
    args: argparse.Namespace,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[str, Any]]:
    spec = requested_encoder_specs()[encoder_name]
    batch_size = batch_size_for_encoder(args, encoder_name)
    records, coco, split_source = build_records(args.data_root, args.split_seed)
    masks_by_image = build_mask_by_image(coco)
    grid_size = grid_size_for_encoder(encoder_name)
    train_augmentation = AugmentationConfig(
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
            augment_config=train_augmentation if split == "train" else AugmentationConfig(),
        )
        for split in ("train", "val", "test")
    }
    generator = data_loader_generator(args.seed, 0)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        worker_init_fn=seed_data_worker,
        collate_fn=_collate_images,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=seed_data_worker,
        generator=data_loader_generator(args.seed, 1),
        collate_fn=_collate_images,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=seed_data_worker,
        generator=data_loader_generator(args.seed, 2),
        collate_fn=_collate_images,
    )
    metadata = {
        "split_source": split_source,
        "split_seed": args.split_seed,
        "grid_size": grid_size,
        "img_size": spec.image_size,
        "feature_dim": spec.feature_dim,
        "model_id": spec.model_id,
        "batch_size": batch_size,
        "train_size": len(datasets["train"]),
        "val_size": len(datasets["val"]),
        "test_size": len(datasets["test"]),
        "train_augmentation": train_augmentation.as_dict(),
    }
    return train_loader, val_loader, test_loader, metadata


def configure_model(encoder_name: str, model_name: str, tuning: str, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    encoder = build_encoder_adapter(encoder_name, tuning)
    if encoder.spec is None:
        raise RuntimeError("Online encoder strategy is missing its encoder specification.")
    spec = encoder.spec
    head = build_head(model_name, input_dim=spec.feature_dim)
    model = ExperimentModel(encoder, head).to(device)
    return model, model_metadata(model, tuning)


def model_metadata(model: ExperimentModel, tuning: str) -> dict[str, Any]:
    if model.encoder.spec is None:
        raise RuntimeError("Online encoder strategy is missing its encoder specification.")
    spec = model.encoder.spec
    encoder_trainable, encoder_total = trainable_parameter_count(model.encoder)
    head_trainable, head_total = trainable_parameter_count(model.head)
    trainable, total = trainable_parameter_count(model)
    if tuning == "frozen" and encoder_trainable != 0:
        raise RuntimeError(f"Frozen encoder unexpectedly has {encoder_trainable} trainable parameters.")
    return {
        "encoder_source": spec.source,
        "model_id": spec.model_id,
        "backbone_finetuned": tuning != "frozen",
        "encoder_trainable_params": encoder_trainable,
        "encoder_total_params": encoder_total,
        "head_trainable_params": head_trainable,
        "head_total_params": head_total,
        "lora_rank": model.encoder.metadata()["lora_rank"],
        "lora_linear_layers": model.encoder.metadata()["lora_linear_layers"],
        "trainable_params": trainable,
        "total_params": total,
    }


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Backward-compatible alias for adapter-only serialization."""
    return adapter_state_dict(model)


def load_trainable_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    """Backward-compatible alias for loading adapter-only weights."""
    load_adapter_state_dict(model, state)


def run_dir_for(args: argparse.Namespace, encoder_name: str, model_name: str, tuning: str, objective: str) -> Path:
    objective_suffix = "" if objective == "none" and len(args.objectives) == 1 else f"_{objective}"
    return args.output_dir / "runs" / f"{encoder_name}_{model_name}_{tuning}{objective_suffix}_seed{args.seed}"


def load_completed_result(
    run_dir: Path,
    require_checkpoint: bool,
    expected_batch_size: int,
    expected_grad_accum_steps: int,
    expected_objective: str,
) -> dict[str, Any] | None:
    metrics_path = run_dir / "metrics.json"
    checkpoint_path = run_dir / "checkpoint_index.json"
    if not metrics_path.exists():
        return None
    if require_checkpoint and not checkpoint_path.exists():
        return None
    with metrics_path.open("r", encoding="utf-8") as f:
        result = json.load(f)
    if int(result.get("batch_size", -1)) != expected_batch_size:
        return None
    if int(result.get("grad_accum_steps", 1)) != expected_grad_accum_steps:
        return None
    if result.get("objective") != expected_objective:
        return None
    if expected_objective.startswith("nce") and result.get("info_nce_version") != info_nce_version_for(expected_objective):
        return None
    if expected_objective.startswith("lejepa") and result.get("sigreg_version") != sigreg_version_for(expected_objective):
        return None
    if result.get("reproducibility_version") != REPRODUCIBILITY_VERSION:
        return None
    return result


def run_experiment(
    encoder_name: str,
    model_name: str,
    tuning: str,
    objective: str,
    loaders: tuple[DataLoader, DataLoader, DataLoader],
    metadata: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    seed_everything(args.seed)
    run_dir = ensure_dir(run_dir_for(args, encoder_name, model_name, tuning, objective))
    expected_batch_size = metadata["batch_size"]
    if args.skip_completed:
        completed = load_completed_result(
            run_dir,
            require_checkpoint=True,
            expected_batch_size=expected_batch_size,
            expected_grad_accum_steps=args.grad_accum_steps,
            expected_objective=objective,
        )
        if completed is not None:
            print(f"skip completed {run_dir.name}", flush=True)
            return completed

    base_train_loader, val_loader, test_loader = loaders
    if objective == "nce_balanced":
        labels = [record.label for record in base_train_loader.dataset.records]
        balanced_sampler = BalancedBatchSampler(labels, metadata["batch_size"], args.seed)
        train_loader = DataLoader(
            base_train_loader.dataset,
            batch_sampler=balanced_sampler,
            num_workers=args.num_workers,
            worker_init_fn=seed_data_worker,
            generator=data_loader_generator(args.seed, 0),
            collate_fn=_collate_images,
        )
        sampling_scheme = "balanced_50_50_with_epoch_resampling"
    else:
        train_loader = base_train_loader
        if train_loader.generator is not None:
            # Every head/objective/rank combination receives the same deterministic
            # sample order for a given experiment seed.
            train_loader.generator.manual_seed(args.seed)
        sampling_scheme = "seeded_random_without_replacement"
    objective_weight = 0.0 if objective == "none" else args.objective_weight
    projector_factory = None
    if objective.startswith("nce") or objective.startswith("lejepa"):
        direct = is_direct_objective(objective)
        projector_factory = lambda: Projector(
            "nce" if objective.startswith("nce") else "lejepa",
            output_dim=args.info_nce_projection_dim,
            projection_type="identity" if direct else "mlp",
            weight=objective_weight,
            temperature=args.info_nce_temp,
            top_k_percent=args.info_nce_top_k_percent,
            negative_tokens=args.info_nce_negative_tokens,
            tokens_per_bag=None if objective == "lejepa_direct" else args.lejepa_tokens_per_bag,
            lejepa_num_slices=args.lejepa_num_slices,
            lejepa_t_max=args.lejepa_t_max,
            lejepa_n_points=args.lejepa_n_points,
        )
    encoder_lr = args.encoder_lr if tuning == "full" else args.lora_lr
    trainer = Trainer(
        lambda: build_encoder_adapter(encoder_name, tuning),
        lambda: build_head(model_name, input_dim=int(metadata["feature_dim"])),
        projector_factory,
        seed=args.seed,
        device=device,
        task=MILTask(tuple(metadata["grid_size"]), args.thresholds, args.label_smoothing),
        optimizer=OptimizerConfig(
            head_lr=args.head_lr,
            encoder_lr=encoder_lr,
            weight_decay=args.weight_decay,
            scheduler=args.scheduler,
            grad_accum_steps=args.grad_accum_steps,
        ),
    )
    model_meta = model_metadata(trainer.model, tuning)
    projector_params = (
        0
        if trainer.model.projector is None
        else sum(parameter.numel() for parameter in trainer.model.projector.parameters())
    )
    model_meta["auxiliary_projector_params"] = projector_params
    model_meta["trainable_params"] += projector_params
    model_meta["total_params"] += projector_params

    def report_epoch(epoch: int, train_metrics: dict[str, float], val_metrics: dict[str, float], current_lr: float) -> None:
        pix_info = ""
        if "best_pix_iou_pos" in val_metrics:
            pix_info = f" val_pix_iou_pos={val_metrics['best_pix_iou_pos']:.3f}@{val_metrics['best_pix_threshold']:.2f}"

        print(
            f"{encoder_name}/{model_name}/{tuning}/{objective} epoch {epoch:02d}: "
            f"lr={current_lr:.2e} "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['acc']:.3f} val_iou_pos={val_metrics['best_iou_pos']:.3f}@{val_metrics['best_threshold']:.2f}"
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
            "model": model_name,
            "regime": tuning,
            "objective": objective,
            "lora_rank": model_meta["lora_rank"],
            "projection_dim": (
                512 if is_direct_objective(objective)
                else args.info_nce_projection_dim if objective != "none" else None
            ),
        },
        on_epoch=report_epoch,
    )
    result = {
        "encoder": encoder_name,
        "model": model_name,
        "tuning": tuning,
        "training_regime": "no_backbone_fine_tuning" if tuning == "frozen" else "backbone_adaptation",
        "seed": args.seed,
        "split_seed": args.split_seed,
        "epochs": args.epochs,
        "optimizer": "AdamW",
        "scheduler": args.scheduler,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": metadata["batch_size"] * args.grad_accum_steps,
        "objective": objective,
        "objective_weight": objective_weight,
        "info_nce_temp": args.info_nce_temp,
        "info_nce_top_k_percent": args.info_nce_top_k_percent,
        "info_nce_negative_tokens": args.info_nce_negative_tokens,
        "info_nce_projection_dim": None if is_direct_objective(objective) else args.info_nce_projection_dim,
        "auxiliary_projection": "identity" if is_direct_objective(objective) else "mlp" if objective != "none" else None,
        "auxiliary_output_dim": 512 if is_direct_objective(objective) else args.info_nce_projection_dim if objective != "none" else None,
        "info_nce_version": info_nce_version_for(objective),
        "sigreg_version": sigreg_version_for(objective),
        "train_sampling": sampling_scheme,
        "balanced_class_draws_per_epoch": len(train_loader) * (metadata["batch_size"] // 2) if objective == "nce_balanced" else None,
        "lejepa_num_slices": args.lejepa_num_slices,
        "lejepa_t_max": args.lejepa_t_max,
        "lejepa_tokens_per_bag": None if objective == "lejepa_direct" else args.lejepa_tokens_per_bag,
        "lejepa_n_points": args.lejepa_n_points,
        "head_lr": args.head_lr,
        "encoder_lr": args.encoder_lr,
        "lora_lr": args.lora_lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        **metadata,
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
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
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
        f"device={device} encoders={','.join(args.encoders)} models={','.join(args.models)} "
        f"tuning={','.join(args.tuning)} objectives={','.join(args.objectives)} "
        f"epochs={args.epochs} seed={args.seed}",
        flush=True,
    )
    print(
        f"optimizer=AdamW head_lr={args.head_lr} encoder_lr={args.encoder_lr} "
        f"lora_lr={args.lora_lr} label_smoothing={args.label_smoothing} "
        f"grad_accum_steps={args.grad_accum_steps}",
        flush=True,
    )
    print(
        f"train_augmentation={args.augment_train} "
        f"color_jitter_strength={args.augment_color_jitter_strength}",
        flush=True,
    )
    if any(objective.startswith("nce") for objective in args.objectives):
        small_batch_encoders = [
            encoder_name
            for encoder_name in args.encoders
            if batch_size_for_encoder(args, encoder_name) < 2
        ]
        if small_batch_encoders:
            print(
                "warning: objective=nce needs at least one positive and one negative bag per batch; "
                f"with batch_size < 2 the NCE loss will be zero for {small_batch_encoders}.",
                flush=True,
            )

    results: list[dict[str, Any]] = []
    for encoder_name in args.encoders:
        train_loader, val_loader, test_loader, metadata = build_loaders(encoder_name, args)
        print(
            f"data={encoder_name} img={metadata['img_size']} grid={metadata['grid_size']} "
            f"batch_size={metadata['batch_size']} effective_batch_size={metadata['batch_size'] * args.grad_accum_steps} "
            f"sizes={metadata['train_size']}/{metadata['val_size']}/{metadata['test_size']} "
            f"split={metadata['split_source']}",
            flush=True,
        )
        loaders = (train_loader, val_loader, test_loader)
        for tuning in args.tuning:
            for model_name in args.models:
                for objective in args.objectives:
                    results.append(run_experiment(encoder_name, model_name, tuning, objective, loaders, metadata, args, device))

    summary_path = args.output_dir / "summary.json"
    merge_json_results(summary_path, results)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
