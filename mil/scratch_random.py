from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from .data import DEFAULT_SPLIT_SEED, FeatureDataset, data_loader_generator, seed_data_worker
from .encoder_adapters import FrozenEncoder
from .encoders import available_encoders
from .heads import build_head, build_seg_head
from .tasks import MILTask, SegmentationTask
from .train import _collate_features, extract_or_load_dpt_features, extract_or_load_features
from .trainer import Trainer
from .utils import auto_device, project_root, reproducibility_metadata, seed_everything


DEFAULT_ENCODERS = ("eupe_vitb16", "dinov3", "tipsv2", "pe-core", "pe-lang", "clip", "siglip")
DEFAULT_HEADS = ("abmil", "transmil", "patchseg", "dpt")
MIL_HEADS = frozenset({"abmil", "transmil"})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate freshly initialized heads without any training."
    )
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--feature-dir", type=Path, default=project_root() / "outputs")
    parser.add_argument("--output", type=Path, default=project_root() / "scratch_random.yml")
    parser.add_argument("--encoders", nargs="+", default=list(DEFAULT_ENCODERS))
    parser.add_argument("--heads", nargs="+", choices=DEFAULT_HEADS, default=list(DEFAULT_HEADS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--img-size", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--feature-batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force-cache", action="store_true")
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


def build_eval_loaders(
    cache: dict[str, Any], args: argparse.Namespace, device: torch.device
) -> dict[str, DataLoader]:
    loaders: dict[str, DataLoader] = {}
    for offset, split in enumerate(("train", "val", "test")):
        dataset = FeatureDataset(cache, split, device=device)
        loaders[split] = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            worker_init_fn=seed_data_worker,
            generator=data_loader_generator(args.seed, offset),
            collate_fn=_collate_features,
        )
    return loaders


def evaluate_random_head(
    encoder_name: str,
    head_name: str,
    cache: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    # Reset before every combination so a head's initialization is independent
    # of the order in which the matrix is evaluated.
    seed_everything(args.seed)
    grid_size = tuple(cache["grid_size"])
    feature_dim = int(cache["feature_dim"])
    if head_name in MIL_HEADS:
        head_factory = lambda: build_head(head_name, input_dim=feature_dim)
        task = MILTask(grid_size, args.thresholds, label_smoothing=0.0)
    else:
        output_size = tuple(cache.get("mask_size", grid_size)) if head_name == "dpt" else grid_size
        head_factory = lambda: build_seg_head(
            head_name,
            input_dim=feature_dim,
            grid_size=grid_size,
            output_size=output_size,
            dpt_readout_type=str(cache.get("dpt_readout_type", "project")),
        )
        task = SegmentationTask("pixel_mask" if head_name == "dpt" else "mask", args.thresholds)

    trainer = Trainer(
        FrozenEncoder.cached,
        head_factory,
        seed=args.seed,
        device=device,
        task=task,
    )
    loaders = build_eval_loaders(cache, args, device)
    metrics = {
        split: task.evaluate(trainer.model, loader, device)
        for split, loader in loaders.items()
    }
    task.finalize_test(metrics["val"], metrics["test"])
    return {
        "encoder": encoder_name,
        "head": head_name,
        "head_task": trainer.model.head.task_type,
        "head_parameters": sum(parameter.numel() for parameter in trainer.model.head.parameters()),
        "feature_dim": feature_dim,
        "img_size": int(cache["img_size"]),
        "grid_size": list(grid_size),
        "split_sizes": {split: len(loader.dataset) for split, loader in loaders.items()},
        "metrics": metrics,
    }


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            yaml.safe_dump(payload, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = auto_device()
    missing = [name for name in args.encoders if name not in available_encoders()]
    if missing:
        raise RuntimeError(f"Requested encoders are not available locally: {missing}")

    print(
        f"device={device} seed={args.seed} training=disabled "
        f"combinations={len(args.encoders) * len(args.heads)}",
        flush=True,
    )
    cache_args = feature_args(args)
    results: list[dict[str, Any]] = []
    for encoder_name in args.encoders:
        token_cache: dict[str, Any] | None = None
        dpt_cache: dict[str, Any] | None = None
        for head_name in args.heads:
            if head_name == "dpt":
                if dpt_cache is None:
                    dpt_cache = extract_or_load_dpt_features(encoder_name, cache_args, device)
                cache = dpt_cache
            else:
                if token_cache is None:
                    token_cache = extract_or_load_features(encoder_name, cache_args, device)
                cache = token_cache
            print(f"evaluate encoder={encoder_name} head={head_name}", flush=True)
            results.append(evaluate_random_head(encoder_name, head_name, cache, args, device))

    payload = {
        "schema_version": 1,
        "experiment": "randomly_initialized_heads_without_training",
        "training_performed": False,
        "encoder_weights": "pretrained_frozen_cached_features",
        "head_initialization_seed": args.seed,
        "split_seed": args.split_seed,
        "encoders": list(args.encoders),
        "heads": list(args.heads),
        "combination_count": len(results),
        "reproducibility": reproducibility_metadata(args.seed, device),
        "results": results,
    }
    write_yaml(args.output, payload)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
