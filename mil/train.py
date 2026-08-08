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

from .data import (
    DEFAULT_SPLIT_SEED,
    FeatureDataset,
    BalancedBatchSampler,
    TileImageDataset,
    build_mask_by_image,
    build_records,
    downsample_mask,
    infer_grid_size,
    resize_mask,
)
from .encoders import available_encoders, build_encoder, requested_encoder_specs
from .metrics import best_threshold, threshold_iou
from .models import build_head
from .utils import auto_device, ensure_dir, merge_json_results, project_root, seed_everything

INFO_NCE_VERSION = "attention_selected_intra_bag_pairs_v1"
DPT_FEATURE_CACHE_VERSION = "four_normalized_vit_intermediates_v2"


class ContrastiveProjectionHead(nn.Module):
    def __init__(self, input_dim: int = 512, output_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features.float())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weakly supervised ABMIL/TransMIL baseline.")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--output-dir", type=Path, default=project_root() / "outputs")
    parser.add_argument("--encoders", nargs="+", default=["eupe_vitb16", "dinov3", "tipsv2", "pe-core", "pe-lang", "clip", "siglip"])
    parser.add_argument("--models", nargs="+", default=["abmil", "transmil"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="Fixed seed used only for the stratified train/val/test split.",
    )
    parser.add_argument("--img-size", type=int, default=0, help="Override encoder-native image size when > 0.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--feature-batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force-cache", action="store_true")
    parser.add_argument("--skip-completed", action="store_true", help="Reuse compatible completed runs.")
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
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90],
    )
    parser.add_argument(
        "--info-nce-weight",
        "--info-nec-weight",
        dest="info_nce_weight",
        type=float,
        default=None,
        help="Deprecated alias for --objective nec --objective-weight.",
    )
    parser.add_argument(
        "--info-nce-temp",
        "--info-nec-temp",
        dest="info_nce_temp",
        type=float,
        default=0.07,
        help="Temperature for the NEC/InfoNCE patch contrastive loss.",
    )
    parser.add_argument(
        "--info-nce-top-k-percent",
        "--info-nec-top-k-percent",
        dest="info_nce_top_k_percent",
        type=float,
        default=0.1,
        help="Fraction of high-attention positive-bag patches used as NEC positives.",
    )
    parser.add_argument(
        "--info-nce-negative-tokens",
        type=int,
        default=128,
        help="Fixed number of negative patch tokens sampled per mixed-class batch.",
    )
    parser.add_argument("--info-nce-projection-dim", type=int, default=128)
    parser.add_argument("--lejepa-num-slices", type=int, default=128, help="Number of random slices for LeJEPA/SIGReg.")
    parser.add_argument("--lejepa-t-max", type=float, default=3.0, help="Maximum integration point for LeJEPA/SIGReg.")
    parser.add_argument("--lejepa-n-points", type=int, default=17, help="Odd number of integration points for LeJEPA/SIGReg.")
    args = parser.parse_args()
    args.objectives = ["nce" if objective == "nec" else objective for objective in args.objective]
    args.objectives = list(dict.fromkeys(args.objectives))
    if args.info_nce_weight is not None:
        if any(objective not in {"none", "nce"} for objective in args.objectives):
            parser.error("--info-nce-weight/--info-nec-weight can only be used with --objective none or nec.")
        args.objectives = ["nce"] if args.info_nce_weight > 0.0 else ["none"]
        args.objective_weight = args.info_nce_weight
    if args.objective_weight < 0.0:
        parser.error("--objective-weight must be >= 0.")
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
    if args.info_nce_weight is not None and args.info_nce_weight < 0.0:
        parser.error("--info-nce-weight must be >= 0.")
    return args


def _collate_images(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "file_name": [item["file_name"] for item in batch],
        "label": torch.stack([item["label"] for item in batch]),
    }


def _collate_features(batch: list[dict[str, object]]) -> dict[str, object]:
    output = {
        "features": torch.stack([item["features"] for item in batch]),
        "label": torch.stack([item["label"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "file_name": [item["file_name"] for item in batch],
    }
    if "pixel_mask" in batch[0]:
        output["pixel_mask"] = torch.stack([item["pixel_mask"] for item in batch])
    if "class_tokens" in batch[0]:
        output["class_tokens"] = torch.stack([item["class_tokens"] for item in batch])
    return output


def feature_cache_path(output_dir: Path, encoder_name: str, img_size: int, split_seed: int) -> Path:
    return output_dir / "features" / f"{encoder_name}_img{img_size}_split{split_seed}.pt"


def dpt_feature_cache_path(output_dir: Path, encoder_name: str, img_size: int, split_seed: int) -> Path:
    return output_dir / "dpt_features" / (
        f"{encoder_name}_img{img_size}_split{split_seed}_{DPT_FEATURE_CACHE_VERSION}.pt"
    )


def ensure_pixel_masks_in_cache(
    cache: dict[str, Any],
    data_root: Path,
    split_seed: int,
    cache_path: Path | None = None,
) -> dict[str, Any]:
    if "pixel_masks" in cache:
        return cache

    records, coco, _ = build_records(data_root, split_seed)
    records_by_name = {record.file_name: record for record in records}
    masks_by_image = build_mask_by_image(coco)
    image_size = int(cache["img_size"])
    pixel_masks = []
    for file_name in cache["file_names"]:
        record = records_by_name[file_name]
        pixel_masks.append(resize_mask(masks_by_image[record.image_id], (image_size, image_size)))
    cache["pixel_masks"] = torch.stack(pixel_masks)
    cache["mask_size"] = [image_size, image_size]
    if cache_path is not None:
        torch.save(cache, cache_path)
    return cache


def info_nce_loss(
    features: torch.Tensor,
    attention: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    top_k_percent: float,
    projector: nn.Module,
    negative_tokens: int = 128,
) -> torch.Tensor:
    positive_bags = labels == 1
    negative_bags = labels == 0
    if not positive_bags.any() or not negative_bags.any():
        return features.new_zeros(())

    num_tokens = features.shape[1]
    top_k = max(2, int(num_tokens * top_k_percent))
    top_k = min(top_k, num_tokens)
    if top_k < 2:
        raise ValueError("InfoNCE requires at least two selected positive tokens per bag.")

    projected = F.normalize(projector(features), p=2, dim=-1)
    anchors: list[torch.Tensor] = []
    positive_keys: list[torch.Tensor] = []
    for bag_projected_all, bag_attention in zip(projected[positive_bags], attention[positive_bags], strict=True):
        top_indices = torch.topk(bag_attention.detach(), k=top_k).indices
        bag_projected = bag_projected_all[top_indices]
        anchors.append(bag_projected)
        # The bag/image is the underlying sample. Pair each selected query with
        # another high-attention key from that same bag; no augmentation view
        # or class-level prototype is required by the InfoNCE objective.
        positive_keys.append(torch.roll(bag_projected, shifts=1, dims=0))

    queries = torch.cat(anchors, dim=0)
    positives = torch.cat(positive_keys, dim=0)
    negatives = projected[negative_bags].flatten(0, 1)
    if negatives.shape[0] < negative_tokens:
        raise ValueError(
            f"NCE requested {negative_tokens} negative tokens, but the batch only has {negatives.shape[0]}."
        )
    selected = torch.randperm(negatives.shape[0], device=negatives.device)[:negative_tokens]
    negatives = negatives[selected]

    positive_logits = (queries * positives).sum(dim=1, keepdim=True)
    negative_logits = queries @ negatives.T
    logits = torch.cat([positive_logits, negative_logits], dim=1) / temperature
    targets = torch.zeros(logits.shape[0], dtype=torch.long, device=features.device)
    return F.cross_entropy(logits, targets)


def build_lejepa_loss(args: argparse.Namespace, device: torch.device) -> nn.Module:
    try:
        import lejepa
    except ModuleNotFoundError as exc:
        missing = exc.name or "dependency"
        raise RuntimeError(
            f"--objective lejepa requires importing lejepa, but '{missing}' is missing. "
            "Run `uv sync` so the pyproject dependencies are installed."
        ) from exc

    try:
        univariate_test = lejepa.univariate.EppsPulley(t_max=args.lejepa_t_max, num_points=args.lejepa_n_points)
    except TypeError:
        univariate_test = lejepa.univariate.EppsPulley(t_max=args.lejepa_t_max, n_points=args.lejepa_n_points)

    loss_fn = lejepa.multivariate.SlicingUnivariateTest(
        univariate_test=univariate_test,
        num_slices=args.lejepa_num_slices,
    )
    return loss_fn.to(device)


def extract_or_load_features(
    encoder_name: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    specs = requested_encoder_specs()
    if encoder_name not in specs:
        available = ", ".join(sorted(specs)) or "none"
        raise ValueError(f"Unknown encoder '{encoder_name}'. Supported requested encoders: {available}.")
    spec = specs[encoder_name]
    image_size = args.img_size if args.img_size > 0 else spec.image_size
    if spec.source == "tipsv2" and image_size != spec.image_size:
        raise ValueError("TIPSv2 checkpoint positional embeddings require the native 448 px image size.")
    cache_path = feature_cache_path(args.output_dir, encoder_name, image_size, args.split_seed)
    if cache_path.exists() and not args.force_cache:
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        return ensure_pixel_masks_in_cache(cache, args.data_root, args.split_seed, cache_path=cache_path)

    encoder, spec = build_encoder(encoder_name)
    records, coco, split_source = build_records(args.data_root, args.split_seed)
    encoder.to(device)
    encoder.eval()

    dataset = TileImageDataset(records, img_size=image_size, mean=spec.mean, std=spec.std)
    loader = DataLoader(
        dataset,
        batch_size=args.feature_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate_images,
    )

    features: list[torch.Tensor] = []
    labels: list[int] = []
    file_names: list[str] = []
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            tokens = encoder(images).detach().cpu().to(torch.float16)
            features.extend(tokens.unbind(0))
            labels.extend(int(value) for value in batch["label"].tolist())
            file_names.extend(batch["file_name"])

    grid_size = infer_grid_size(features[0].shape[0])
    masks_by_image = build_mask_by_image(coco)
    masks = [downsample_mask(masks_by_image[record.image_id], grid_size) for record in records]
    pixel_masks = [resize_mask(masks_by_image[record.image_id], (image_size, image_size)) for record in records]
    cache = {
        "encoder": encoder_name,
        "encoder_source": spec.source,
        "model_id": spec.model_id,
        "feature_dim": spec.feature_dim,
        "patch_size": spec.patch_size,
        "img_size": image_size,
        "mean": spec.mean,
        "std": spec.std,
        "grid_size": grid_size,
        "mask_size": [image_size, image_size],
        "features": torch.stack(features),
        "labels": torch.tensor(labels, dtype=torch.long),
        "masks": torch.stack(masks),
        "pixel_masks": torch.stack(pixel_masks),
        "file_names": file_names,
        "splits": [record.split for record in records],
        "split_source": split_source,
        "split_seed": args.split_seed,
    }
    ensure_dir(cache_path.parent)
    torch.save(cache, cache_path)
    return cache


def extract_or_load_dpt_features(
    encoder_name: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Cache the four normalized ViT intermediates required by the TIPSv2 DPT decoder."""
    specs = requested_encoder_specs()
    if encoder_name not in specs:
        available = ", ".join(sorted(specs)) or "none"
        raise ValueError(f"Unknown encoder '{encoder_name}'. Supported requested encoders: {available}.")
    spec = specs[encoder_name]
    image_size = args.img_size if args.img_size > 0 else spec.image_size
    if spec.source == "tipsv2" and image_size != spec.image_size:
        raise ValueError("TIPSv2 checkpoint positional embeddings require the native 448 px image size.")

    cache_path = dpt_feature_cache_path(args.output_dir, encoder_name, image_size, args.split_seed)
    if cache_path.exists() and not args.force_cache:
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cache.get("dpt_feature_cache_version") == DPT_FEATURE_CACHE_VERSION:
            return ensure_pixel_masks_in_cache(cache, args.data_root, args.split_seed, cache_path=cache_path)

    encoder, spec = build_encoder(encoder_name)
    if not hasattr(encoder, "forward_dpt_intermediates"):
        raise RuntimeError(f"Encoder '{encoder_name}' does not expose DPT intermediate features.")
    records, coco, split_source = build_records(args.data_root, args.split_seed)
    encoder.to(device)
    encoder.eval()

    dataset = TileImageDataset(records, img_size=image_size, mean=spec.mean, std=spec.std)
    loader = DataLoader(
        dataset,
        batch_size=args.feature_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=_collate_images,
    )

    feature_maps: list[torch.Tensor] = []
    class_tokens: list[torch.Tensor] = []
    final_features: list[torch.Tensor] = []
    labels: list[int] = []
    file_names: list[str] = []
    standard_cache_path = feature_cache_path(args.output_dir, encoder_name, image_size, args.split_seed)
    write_standard_cache = args.force_cache or not standard_cache_path.exists()
    grid_size: tuple[int, int] | None = None
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            intermediates = encoder.forward_dpt_intermediates(images)
            if len(intermediates) != 4:
                raise RuntimeError(f"DPT requires four intermediate layers, got {len(intermediates)}.")
            maps = torch.stack([feature_map for _, feature_map in intermediates], dim=1)
            cls_values = [cls_token for cls_token, _ in intermediates]
            if spec.dpt_readout_type == "project":
                if any(cls_token is None for cls_token in cls_values):
                    raise RuntimeError(f"Encoder '{encoder_name}' requires actual CLS tokens for DPT readout.")
                cls = torch.stack([cls_token for cls_token in cls_values if cls_token is not None], dim=1)
            else:
                cls = None
            if maps.ndim != 5 or (cls is not None and cls.ndim != 3):
                raise RuntimeError(
                    f"Invalid DPT intermediate shapes: feature_maps={tuple(maps.shape)} "
                    f"class_tokens={None if cls is None else tuple(cls.shape)}"
                )
            if maps.shape[2] != spec.feature_dim:
                raise RuntimeError(
                    f"DPT feature dimension {maps.shape[2]} does not match configured {spec.feature_dim}."
                )
            current_grid = (int(maps.shape[-2]), int(maps.shape[-1]))
            if grid_size is None:
                grid_size = current_grid
            elif current_grid != grid_size:
                raise RuntimeError(f"DPT feature grid changed from {grid_size} to {current_grid}.")

            maps_cpu = maps.detach().cpu().to(torch.float16)
            feature_maps.extend(maps_cpu.unbind(0))
            if cls is not None:
                cls_cpu = cls.detach().cpu().to(torch.float16)
                class_tokens.extend(cls_cpu.unbind(0))
            if write_standard_cache:
                final = maps_cpu[:, -1].flatten(2).transpose(1, 2)
                final_features.extend(final.unbind(0))
            labels.extend(int(value) for value in batch["label"].tolist())
            file_names.extend(batch["file_name"])

    if grid_size is None:
        raise RuntimeError("Cannot build a DPT cache from an empty dataset.")
    masks_by_image = build_mask_by_image(coco)
    masks = [downsample_mask(masks_by_image[record.image_id], grid_size) for record in records]
    pixel_masks = [resize_mask(masks_by_image[record.image_id], (image_size, image_size)) for record in records]
    shared = {
        "encoder": encoder_name,
        "encoder_source": spec.source,
        "model_id": spec.model_id,
        "feature_dim": spec.feature_dim,
        "patch_size": spec.patch_size,
        "img_size": image_size,
        "mean": spec.mean,
        "std": spec.std,
        "grid_size": grid_size,
        "mask_size": [image_size, image_size],
        "labels": torch.tensor(labels, dtype=torch.long),
        "masks": torch.stack(masks),
        "pixel_masks": torch.stack(pixel_masks),
        "file_names": file_names,
        "splits": [record.split for record in records],
        "split_source": split_source,
        "split_seed": args.split_seed,
    }
    cache = {
        **shared,
        "features": torch.stack(feature_maps),
        "dpt_intermediate_layers": list(spec.dpt_intermediate_layers),
        "dpt_readout_type": spec.dpt_readout_type,
        "dpt_feature_cache_version": DPT_FEATURE_CACHE_VERSION,
    }
    if class_tokens:
        cache["class_tokens"] = torch.stack(class_tokens)
    ensure_dir(cache_path.parent)
    torch.save(cache, cache_path)

    if write_standard_cache:
        standard_cache = {**shared, "features": torch.stack(final_features)}
        ensure_dir(standard_cache_path.parent)
        torch.save(standard_cache, standard_cache_path)
    return cache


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
) -> dict[str, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0
    total_ce_loss = 0.0
    total_nce_loss = 0.0
    nce_active_batches = 0
    num_batches = 0
    for batch in loader:
        num_batches += 1
        features = batch["features"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(features)
        ce_loss = criterion(output["logits"], labels)
        loss = ce_loss
        nce_loss = features.new_zeros(())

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

        loss.backward()
        optimizer.step()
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


def load_completed_frozen_result(
    run_dir: Path,
    objective: str,
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    metrics_path = run_dir / "metrics.json"
    checkpoint_path = run_dir / "best_head.pt"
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
        "objective": objective,
    }
    if any(result.get(key) != value for key, value in expected.items()):
        return None
    if objective.startswith("nce") and result.get("info_nce_version") != INFO_NCE_VERSION:
        return None
    return result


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
        features = batch["features"].to(device)
        labels = batch["label"].to(device)
        output = model(features)
        loss = criterion(output["logits"], labels)
        total_loss += float(loss.detach().cpu()) * labels.numel()
        total_correct += int((output["logits"].argmax(dim=1) == labels).sum().detach().cpu())
        total += labels.numel()
        all_attention.append(output["attention"].detach().cpu().reshape(-1, *grid_size))
        all_masks.append(batch["mask"].detach().cpu())
        all_labels.append(batch["label"].detach().cpu())
        if "pixel_mask" in batch:
            all_pixel_masks.append(batch["pixel_mask"].detach().cpu())

    metrics = {
        "loss": total_loss / total,
        "acc": total_correct / total,
    }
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


def run_experiment(
    encoder_name: str,
    model_name: str,
    objective: str,
    cache: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    seed_everything(args.seed)
    objective_suffix = "" if objective == "none" and len(args.objectives) == 1 else f"_{objective}"
    run_dir = ensure_dir(args.output_dir / "runs" / f"{encoder_name}_{model_name}{objective_suffix}_seed{args.seed}")
    if args.skip_completed:
        completed = load_completed_frozen_result(run_dir, objective, args)
        if completed is not None:
            print(f"skip completed {run_dir.name}", flush=True)
            return completed

    train_dataset = FeatureDataset(cache, "train", device=device)
    val_dataset = FeatureDataset(cache, "val", device=device)
    test_dataset = FeatureDataset(cache, "test", device=device)

    train_labels = [int(train_dataset.labels[index].item()) for index in train_dataset.indices]
    if objective == "nce_balanced":
        train_sampler = BalancedBatchSampler(train_labels, args.batch_size, args.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_sampler,
            num_workers=args.num_workers,
            collate_fn=_collate_features,
        )
        sampling_scheme = "balanced_50_50_with_epoch_resampling"
    else:
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=args.num_workers,
            collate_fn=_collate_features,
        )
        sampling_scheme = "seeded_random_without_replacement"
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate_features)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate_features)

    model = build_head(model_name, input_dim=int(cache["feature_dim"])).to(device)
    info_nce_projector = None
    if objective.startswith("nce"):
        info_nce_projector = ContrastiveProjectionHead(512, args.info_nce_projection_dim).to(device)
        model.add_module("contrastive_projector", info_nce_projector)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, args.epochs // 3), gamma=0.1)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    grid_size = tuple(cache["grid_size"])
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
        )
        val_metrics = evaluate(model, val_loader, criterion, device, grid_size, args.thresholds)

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
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        pix_info = ""
        if "best_pix_iou_pos" in val_metrics:
            pix_info = f" val_pix_iou_pos={val_metrics['best_pix_iou_pos']:.3f}@{val_metrics['best_pix_threshold']:.2f}"

        print(
            f"{encoder_name}/{model_name}/{objective} epoch {epoch:02d}: "
            f"lr={current_lr:.2e} "
            f"train_loss={train_metrics['loss']:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['acc']:.3f} val_iou_pos={val_metrics['best_iou_pos']:.3f}@{val_metrics['best_threshold']:.2f}"
            f"{pix_info}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_loader, criterion, device, grid_size, args.thresholds)
    test_metrics = evaluate(model, test_loader, criterion, device, grid_size, args.thresholds)
    result = {
        "encoder": encoder_name,
        "model": model_name,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "epochs": args.epochs,
        "optimizer": "AdamW",
        "scheduler": args.scheduler,
        "label_smoothing": args.label_smoothing,
        "objective": objective,
        "objective_weight": objective_weight,
        "info_nce_temp": args.info_nce_temp,
        "info_nce_top_k_percent": args.info_nce_top_k_percent,
        "info_nce_negative_tokens": args.info_nce_negative_tokens,
        "info_nce_projection_dim": args.info_nce_projection_dim,
        "info_nce_version": INFO_NCE_VERSION if objective.startswith("nce") else None,
        "batch_size": args.batch_size,
        "effective_batch_size": args.batch_size,
        "train_sampling": sampling_scheme,
        "balanced_class_draws_per_epoch": len(train_loader) * (args.batch_size // 2) if objective == "nce_balanced" else None,
        "lejepa_num_slices": args.lejepa_num_slices,
        "lejepa_n_points": args.lejepa_n_points,
        "split_source": cache["split_source"],
        "img_size": cache["img_size"],
        "grid_size": list(cache["grid_size"]),
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "best_val": val_metrics,
        "test": test_metrics,
        "history": history,
    }

    torch.save(best_state, run_dir / "best_head.pt")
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
    if not local_encoders:
        raise RuntimeError("No local pretrained encoders with weights were found under base_models/.")
    print(f"device={device} available_encoders={','.join(sorted(local_encoders))}", flush=True)
    print(
        f"epochs={args.epochs} seed={args.seed} optimizer=AdamW "
        f"label_smoothing={args.label_smoothing} objectives={','.join(args.objectives)}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    for encoder_name in args.encoders:
        cache = extract_or_load_features(encoder_name, args, device)
        print(
            f"features={encoder_name} samples={len(cache['file_names'])} "
            f"grid={tuple(cache['grid_size'])} split_source={cache['split_source']}",
            flush=True,
        )
        for model_name in args.models:
            for objective in args.objectives:
                results.append(run_experiment(encoder_name, model_name, objective, cache, args, device))

    summary_path = args.output_dir / "summary.json"
    merge_json_results(summary_path, results)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
