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
    BalancedBatchSampler,
    TileMILDataset,
    build_mask_by_image,
    build_records,
)
from .encoders import available_encoders, build_encoder, requested_encoder_specs
from .lora import inject_lora, mark_lora_trainable, trainable_parameter_count
from .metrics import best_threshold, threshold_iou
from .models import build_head
from .train import (
    INFO_NCE_VERSION,
    ContrastiveProjectionHead,
    build_lejepa_loss,
    info_nce_loss,
)
from .utils import auto_device, ensure_dir, merge_json_results, project_root, seed_everything


class ImageMILModel(nn.Module):
    def __init__(self, encoder: nn.Module, head: nn.Module, freeze_encoder: bool = False) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        self.freeze_encoder = freeze_encoder

    def train(self, mode: bool = True) -> ImageMILModel:
        super().train(mode)
        if self.freeze_encoder:
            # A frozen backbone must also keep dropout/batch-normalization in eval mode.
            self.encoder.eval()
        return self

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.freeze_encoder:
            with torch.no_grad():
                features = self.encoder(images)
        else:
            features = self.encoder(images)
        return self.head(features)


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
    parser.add_argument("--save-checkpoints", action="store_true")
    parser.add_argument("--skip-completed", action="store_true", help="Reuse completed run metrics instead of retraining.")
    parser.add_argument("--augment-train", action="store_true", help="Apply train-time rotation, flip, and color distortion.")
    parser.add_argument("--augment-color-jitter-strength", type=float, default=0.2)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["none", "cosine", "step"])
    parser.add_argument(
        "--objective",
        nargs="+",
        choices=["none", "nce", "nec", "nce_balanced", "lejepa"],
        default=["none"],
        help="Sweep none, seeded-shuffle NCE, balanced-batch NCE, and/or LeJEPA.",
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
    if "lejepa" in args.objectives and args.objective_weight > 0.0 and args.lejepa_num_slices <= 0:
        parser.error("--lejepa-num-slices must be > 0 when LeJEPA is enabled.")
    if "lejepa" in args.objectives and args.objective_weight > 0.0 and args.lejepa_t_max <= 0.0:
        parser.error("--lejepa-t-max must be > 0 when LeJEPA is enabled.")
    if "lejepa" in args.objectives and args.objective_weight > 0.0 and args.lejepa_n_points % 2 != 1:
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
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        collate_fn=_collate_images,
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate_images,
    )
    test_loader = DataLoader(
        datasets["test"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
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
    full_tune = tuning == "full"
    encoder, spec = build_encoder(encoder_name, frozen=not full_tune)
    lora_rank: int | None = None
    replaced = 0
    if tuning.startswith("lora"):
        lora_rank = int(tuning.replace("lora", ""))
        replaced = inject_lora(encoder.model, rank=lora_rank, alpha=lora_rank)
        mark_lora_trainable(encoder.model)
    head = build_head(model_name, input_dim=spec.feature_dim)
    model = ImageMILModel(encoder, head, freeze_encoder=tuning == "frozen").to(device)
    encoder_trainable, encoder_total = trainable_parameter_count(model.encoder)
    head_trainable, head_total = trainable_parameter_count(model.head)
    trainable, total = trainable_parameter_count(model)
    if tuning == "frozen" and encoder_trainable != 0:
        raise RuntimeError(f"Frozen encoder unexpectedly has {encoder_trainable} trainable parameters.")
    return model, {
        "encoder_source": spec.source,
        "model_id": spec.model_id,
        "backbone_finetuned": tuning != "frozen",
        "encoder_trainable_params": encoder_trainable,
        "encoder_total_params": encoder_total,
        "head_trainable_params": head_trainable,
        "head_total_params": head_total,
        "lora_rank": lora_rank,
        "lora_linear_layers": replaced,
        "trainable_params": trainable,
        "total_params": total,
    }


def optimizer_for(model: nn.Module, tuning: str, args: argparse.Namespace) -> torch.optim.Optimizer:
    head_params = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("encoder.") and parameter.requires_grad
    ]
    encoder_params = [parameter for parameter in model.encoder.parameters() if parameter.requires_grad]
    groups: list[dict[str, object]] = []
    if encoder_params:
        groups.append({"params": encoder_params, "lr": args.encoder_lr if tuning == "full" else args.lora_lr})
    if head_params:
        groups.append({"params": head_params, "lr": args.head_lr})
    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    objective: str = "none",
    objective_weight: float = 0.0,
    info_nce_temp: float = 0.07,
    info_nce_top_k_percent: float = 0.1,
    info_nce_negative_tokens: int = 128,
    info_nce_projector: nn.Module | None = None,
    lejepa_loss_fn: nn.Module | None = None,
    grad_accum_steps: int = 1,
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    total_ce_loss = 0.0
    total_nce_loss = 0.0
    nce_active_batches = 0
    optimizer.zero_grad(set_to_none=True)
    num_batches = len(loader)
    for batch_index, batch in enumerate(loader, start=1):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        output = model(images)
        ce_loss = criterion(output["logits"], labels)
        loss = ce_loss
        nce_loss = images.new_zeros(())
        if objective.startswith("nce") and objective_weight > 0.0:
            if info_nce_projector is None:
                raise RuntimeError("InfoNCE objective selected without a projection head.")
            nce_loss = info_nce_loss(
                output["feat"],
                output["attention"],
                labels,
                temperature=info_nce_temp,
                top_k_percent=info_nce_top_k_percent,
                projector=info_nce_projector,
                negative_tokens=info_nce_negative_tokens,
            )
            nce_active_batches += int((labels == 0).any() and (labels == 1).any())
            loss = loss + objective_weight * nce_loss
        elif objective == "lejepa" and objective_weight > 0.0:
            if lejepa_loss_fn is None:
                raise RuntimeError("LeJEPA objective selected but no LeJEPA loss function was configured.")
            embeddings = output["feat"].flatten(0, 1).float()
            loss = loss + objective_weight * lejepa_loss_fn(embeddings)
        window_start = ((batch_index - 1) // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, num_batches - window_start)
        (loss / window_size).backward()
        if batch_index % grad_accum_steps == 0 or batch_index == num_batches:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.detach().cpu()) * labels.numel()
        total_ce_loss += float(ce_loss.detach().cpu()) * labels.numel()
        total_nce_loss += float(nce_loss.detach().cpu()) * labels.numel()
        total_correct += int((output["logits"].argmax(dim=1) == labels).sum().detach().cpu())
        total += labels.numel()
    return {
        "loss": total_loss / total,
        "ce_loss": total_ce_loss / total,
        "nce_loss": total_nce_loss / total,
        "nce_active_fraction": nce_active_batches / num_batches if objective.startswith("nce") else 0.0,
        "acc": total_correct / total,
    }


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    grid_size: tuple[int, int],
    thresholds: list[float],
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    all_attention: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_pixel_masks: list[torch.Tensor] = []
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        output = model(images)
        loss = criterion(output["logits"], labels)
        total_loss += float(loss.detach().cpu()) * labels.numel()
        total_correct += int((output["logits"].argmax(dim=1) == labels).sum().detach().cpu())
        total += labels.numel()
        all_attention.append(output["attention"].detach().cpu().reshape(-1, *grid_size))
        all_masks.append(batch["mask"].detach().cpu())
        all_labels.append(batch["label"].detach().cpu())
        if "pixel_mask" in batch:
            all_pixel_masks.append(batch["pixel_mask"].detach().cpu())
    metrics = {"loss": total_loss / total, "acc": total_correct / total}
    metrics.update(
        threshold_iou(
            torch.cat(all_attention, dim=0),
            torch.cat(all_masks, dim=0),
            torch.cat(all_labels, dim=0),
            thresholds,
        )
    )
    threshold, iou = best_threshold(metrics, prefix="iou_pos")
    metrics["best_threshold"] = threshold
    metrics["best_iou_pos"] = iou

    if all_pixel_masks:
        import torch.nn.functional as F
        attention = torch.cat(all_attention, dim=0)
        pixel_masks = torch.cat(all_pixel_masks, dim=0)
        attn_4d = attention.unsqueeze(1)
        upscaled_attn = F.interpolate(
            attn_4d,
            size=pixel_masks.shape[1:],
            mode="bilinear",
            align_corners=False
        ).squeeze(1)
        pixel_metrics = threshold_iou(
            upscaled_attn,
            pixel_masks,
            torch.cat(all_labels, dim=0),
            thresholds,
        )
        metrics.update({f"pix_{key}": value for key, value in pixel_metrics.items()})
        pix_threshold, pix_iou = best_threshold(metrics, prefix="pix_iou_pos")
        metrics["best_pix_threshold"] = pix_threshold
        metrics["best_pix_iou_pos"] = pix_iou

    return metrics


def trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def load_trainable_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    named = dict(model.named_parameters())
    for name, value in state.items():
        named[name].data.copy_(value.to(named[name].device))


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
    checkpoint_path = run_dir / "best_trainable.pt"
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
    if expected_objective.startswith("nce") and result.get("info_nce_version") != INFO_NCE_VERSION:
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
            require_checkpoint=args.save_checkpoints,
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
    model, model_meta = configure_model(encoder_name, model_name, tuning, device)
    info_nce_projector = None
    if objective.startswith("nce"):
        info_nce_projector = ContrastiveProjectionHead(512, args.info_nce_projection_dim).to(device)
        model.add_module("contrastive_projector", info_nce_projector)
        projector_params = sum(parameter.numel() for parameter in info_nce_projector.parameters())
        model_meta["contrastive_projector_params"] = projector_params
        model_meta["trainable_params"] += projector_params
        model_meta["total_params"] += projector_params
    else:
        model_meta["contrastive_projector_params"] = 0
    optimizer = optimizer_for(model, tuning, args)

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, args.epochs // 3), gamma=0.1)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    objective_weight = 0.0 if objective == "none" else args.objective_weight
    lejepa_loss_fn = build_lejepa_loss(args, device) if objective == "lejepa" and objective_weight > 0.0 else None

    history: list[dict[str, Any]] = []
    best_val = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            objective=objective,
            objective_weight=objective_weight,
            info_nce_temp=args.info_nce_temp,
            info_nce_top_k_percent=args.info_nce_top_k_percent,
            info_nce_negative_tokens=args.info_nce_negative_tokens,
            info_nce_projector=info_nce_projector,
            lejepa_loss_fn=lejepa_loss_fn,
            grad_accum_steps=args.grad_accum_steps,
        )
        val_metrics = evaluate(model, val_loader, criterion, device, metadata["grid_size"], args.thresholds)

        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_metrics["loss"],
            "train_acc": train_metrics["acc"],
            "train_ce_loss": train_metrics["ce_loss"],
            "train_nce_loss": train_metrics["nce_loss"],
            "train_nce_active_fraction": train_metrics["nce_active_fraction"],
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        if val_metrics["best_iou_pos"] > best_val:
            best_val = val_metrics["best_iou_pos"]
            best_state = trainable_state_dict(model)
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

    if best_state is not None:
        load_trainable_state_dict(model, best_state)
    val_metrics = evaluate(model, val_loader, criterion, device, metadata["grid_size"], args.thresholds)
    test_metrics = evaluate(model, test_loader, criterion, device, metadata["grid_size"], args.thresholds)
    val_selected_threshold = val_metrics["best_threshold"]
    test_metrics["val_selected_threshold"] = val_selected_threshold
    test_metrics["val_selected_iou_pos"] = test_metrics[f"iou_pos@{val_selected_threshold:.2f}"]
    if "best_pix_threshold" in val_metrics:
        val_selected_pix_threshold = val_metrics["best_pix_threshold"]
        test_metrics["val_selected_pix_threshold"] = val_selected_pix_threshold
        test_metrics["val_selected_pix_iou_pos"] = test_metrics[
            f"pix_iou_pos@{val_selected_pix_threshold:.2f}"
        ]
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
        "info_nce_projection_dim": args.info_nce_projection_dim,
        "info_nce_version": INFO_NCE_VERSION if objective.startswith("nce") else None,
        "train_sampling": sampling_scheme,
        "balanced_class_draws_per_epoch": len(train_loader) * (metadata["batch_size"] // 2) if objective == "nce_balanced" else None,
        "lejepa_num_slices": args.lejepa_num_slices,
        "lejepa_n_points": args.lejepa_n_points,
        "head_lr": args.head_lr,
        "encoder_lr": args.encoder_lr,
        "lora_lr": args.lora_lr,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        **metadata,
        **model_meta,
        "best_val": val_metrics,
        "test": test_metrics,
        "history": history,
    }

    if args.save_checkpoints and best_state is not None:
        torch.save(best_state, run_dir / "best_trainable.pt")
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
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
