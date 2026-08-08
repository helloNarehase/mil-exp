from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .checkpoints import best_adapter_checkpoint, load_adapter_checkpoint, load_adapter_state_dict
from .data import DEFAULT_SPLIT_SEED, TileRecord, build_records, make_image_transform
from .encoders import requested_encoder_specs
from .metrics import binary_iou, minmax_normalize
from .models import build_head
from .train_finetune import configure_model, load_trainable_state_dict
from .utils import auto_device, ensure_dir, project_root, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export MIL attention and Grad-CAM-style explanations.")
    parser.add_argument("--data-root", type=Path, default=project_root() / "data")
    parser.add_argument("--output-dir", type=Path, default=project_root() / "explain")
    parser.add_argument("--frozen-dir", type=Path, default=project_root() / "outputs")
    parser.add_argument("--finetune-dir", type=Path, default=project_root() / "outputs_finetune")
    parser.add_argument("--include-frozen", action="store_true", default=True)
    parser.add_argument("--include-finetune", action="store_true", default=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all samples in the split.")
    parser.add_argument("--image-size", type=int, default=512, help="Overlay export size.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED)
    return parser.parse_args()


def normalize_2d(array: torch.Tensor) -> torch.Tensor:
    return minmax_normalize(array[None])[0].detach().cpu()


def iou_for_heatmap(heatmap: torch.Tensor, mask: torch.Tensor, threshold: float) -> float:
    pred = normalize_2d(heatmap)[None] >= threshold
    return float(binary_iou(pred, mask.bool()[None]).item())


def colorize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = np.clip(heatmap, 0.0, 1.0)
    color = np.zeros((*heatmap.shape, 3), dtype=np.float32)
    color[..., 0] = 255.0
    color[..., 1] = 220.0 * heatmap
    color[..., 2] = 30.0 * (1.0 - heatmap)
    return color


def mask_edges(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    edges = np.zeros_like(mask, dtype=bool)
    edges[:-1, :] |= mask[:-1, :] != mask[1:, :]
    edges[1:, :] |= mask[:-1, :] != mask[1:, :]
    edges[:, :-1] |= mask[:, :-1] != mask[:, 1:]
    edges[:, 1:] |= mask[:, :-1] != mask[:, 1:]
    return edges


def save_overlay(
    image_path: Path,
    heatmap: torch.Tensor,
    mask: torch.Tensor,
    out_path: Path,
    export_size: int,
) -> None:
    base = Image.open(image_path).convert("RGB").resize((export_size, export_size), Image.Resampling.BILINEAR)
    heat = Image.fromarray((normalize_2d(heatmap).numpy() * 255).astype(np.uint8)).resize(
        (export_size, export_size),
        Image.Resampling.BILINEAR,
    )
    mask_img = Image.fromarray(mask.cpu().numpy().astype(np.uint8) * 255).resize(
        (export_size, export_size),
        Image.Resampling.NEAREST,
    )
    base_np = np.asarray(base).astype(np.float32)
    heat_np = np.asarray(heat).astype(np.float32) / 255.0
    color = colorize_heatmap(heat_np)
    alpha = (0.15 + 0.55 * heat_np)[..., None]
    out = base_np * (1.0 - alpha) + color * alpha
    edges = mask_edges(np.asarray(mask_img) > 0)
    out[edges] = np.array([0, 255, 80], dtype=np.float32)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(out_path)


def split_records(records: list[TileRecord], split: str, max_samples: int) -> list[TileRecord]:
    selected = [record for record in records if record.split == split]
    if max_samples > 0:
        selected = selected[:max_samples]
    return selected


def frozen_cache_path(output_dir: Path, encoder: str, img_size: int, split_seed: int) -> Path:
    return output_dir / "features" / f"{encoder}_img{img_size}_split{split_seed}.pt"


def gradcam_from_features(head: torch.nn.Module, features: torch.Tensor, device: torch.device) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    feature_var = features[None].float().to(device).detach().requires_grad_(True)
    output = head(feature_var)
    score = output["logits"][0, 1]
    head.zero_grad(set_to_none=True)
    score.backward()
    grad = feature_var.grad.detach()[0]
    cam = torch.relu((grad * feature_var.detach()[0]).sum(dim=-1))
    return {key: value.detach().cpu() for key, value in output.items()}, cam.detach().cpu()


def gradcam_from_image_model(
    model: torch.nn.Module,
    image: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    image = image[None].to(device)
    features = model.encoder(image)
    features.retain_grad()
    output = model.head(features)
    score = output["logits"][0, 1]
    model.zero_grad(set_to_none=True)
    score.backward()
    grad = features.grad.detach()[0]
    cam = torch.relu((grad * features.detach()[0]).sum(dim=-1))
    return {key: value.detach().cpu() for key, value in output.items()}, cam.detach().cpu()


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def export_sample(
    *,
    run_dir: Path,
    run_key: str,
    record: TileRecord,
    label: int,
    mask: torch.Tensor,
    output: dict[str, torch.Tensor],
    gradcam: torch.Tensor,
    best_threshold: float,
    image_path: Path,
    export_size: int,
) -> dict[str, Any]:
    logits = output["logits"][0]
    prob = float(torch.softmax(logits, dim=0)[1].item())
    attention = output["attention"][0].reshape(mask.shape)
    gradcam = gradcam.reshape(mask.shape)

    stem = Path(record.file_name).stem
    heatmap_dir = ensure_dir(run_dir / "heatmaps")
    attention_dir = ensure_dir(run_dir / "overlays_attention")
    gradcam_dir = ensure_dir(run_dir / "overlays_gradcam")
    npz_path = heatmap_dir / f"{stem}.npz"
    attention_overlay = attention_dir / f"{stem}.png"
    gradcam_overlay = gradcam_dir / f"{stem}.png"
    np.savez_compressed(
        npz_path,
        attention=normalize_2d(attention).numpy().astype(np.float32),
        gradcam=normalize_2d(gradcam).numpy().astype(np.float32),
        mask=mask.cpu().numpy().astype(np.uint8),
        label=np.array(label, dtype=np.int64),
        prob_positive=np.array(prob, dtype=np.float32),
        best_threshold=np.array(best_threshold, dtype=np.float32),
    )
    save_overlay(image_path, attention, mask, attention_overlay, export_size)
    save_overlay(image_path, gradcam, mask, gradcam_overlay, export_size)
    return {
        "run": run_key,
        "file_name": record.file_name,
        "label": label,
        "prob_positive": prob,
        "attention_iou_best_threshold": iou_for_heatmap(attention, mask, best_threshold),
        "gradcam_iou_best_threshold": iou_for_heatmap(gradcam, mask, best_threshold),
        "best_threshold": best_threshold,
        "heatmap_npz": str(npz_path),
        "attention_overlay": str(attention_overlay),
        "gradcam_overlay": str(gradcam_overlay),
    }


def export_frozen_run(
    result: dict[str, Any],
    records_by_name: dict[str, TileRecord],
    selected_records: list[TileRecord],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    encoder = result["encoder"]
    model_name = result["model"]
    run_key = f"frozen_{encoder}_{model_name}"
    run_src = args.frozen_dir / "runs" / f"{encoder}_{model_name}_seed{result['seed']}"
    head_path = best_adapter_checkpoint(run_src) if (run_src / "checkpoint_index.json").exists() else run_src / "best_head.pt"
    split_seed = int(result.get("split_seed", args.split_seed))
    cache_path = frozen_cache_path(args.frozen_dir, encoder, int(result["img_size"]), split_seed)
    run_out = ensure_dir(args.output_dir / "frozen" / f"{encoder}_{model_name}")
    if not head_path.exists() or not cache_path.exists():
        return {"run": run_key, "status": "missing_checkpoint_or_cache", "path": str(run_out)}

    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    head = build_head(model_name, input_dim=int(cache["feature_dim"])).to(device)
    state = load_adapter_checkpoint(head_path)
    state = {key: value for key, value in state.items() if not key.startswith(("auxiliary_projector.", "contrastive_projector."))}
    load_adapter_state_dict(head, state)
    head.eval()
    file_to_index = {name: index for index, name in enumerate(cache["file_names"])}
    rows: list[dict[str, Any]] = []
    for record in selected_records:
        idx = file_to_index[record.file_name]
        output, gradcam = gradcam_from_features(head, cache["features"][idx], device)
        rows.append(
            export_sample(
                run_dir=run_out,
                run_key=run_key,
                record=records_by_name[record.file_name],
                label=int(cache["labels"][idx]),
                mask=cache["masks"][idx],
                output=output,
                gradcam=gradcam,
                best_threshold=float(result["test"]["best_threshold"]),
                image_path=record.image_path,
                export_size=args.image_size,
            )
        )
    write_rows(run_out / "samples.csv", rows)
    return summarize_rows(run_key, "ok", run_out, rows)


def export_finetune_run(
    result: dict[str, Any],
    selected_records: list[TileRecord],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    encoder = result["encoder"]
    model_name = result["model"]
    tuning = result["tuning"]
    run_key = f"finetune_{encoder}_{model_name}_{tuning}"
    run_src = args.finetune_dir / "runs" / f"{encoder}_{model_name}_{tuning}_seed{result['seed']}"
    state_path = best_adapter_checkpoint(run_src) if (run_src / "checkpoint_index.json").exists() else run_src / "best_trainable.pt"
    run_out = ensure_dir(args.output_dir / "finetune" / f"{encoder}_{model_name}_{tuning}")
    if not state_path.exists():
        return {"run": run_key, "status": "missing_trainable_checkpoint", "path": str(run_out)}

    seed_everything(int(result["seed"]))
    model, _ = configure_model(encoder, model_name, tuning, device)
    state = load_adapter_checkpoint(state_path)
    state = {key: value for key, value in state.items() if not key.startswith(("auxiliary_projector.", "contrastive_projector."))}
    load_trainable_state_dict(model, state)
    model.eval()
    spec = requested_encoder_specs()[encoder]
    transform = make_image_transform(spec.image_size, spec.mean, spec.std)
    cache = torch.load(
        frozen_cache_path(
            args.frozen_dir,
            encoder,
            spec.image_size,
            int(result.get("split_seed", args.split_seed)),
        ),
        map_location="cpu",
        weights_only=False,
    )
    file_to_index = {name: index for index, name in enumerate(cache["file_names"])}
    rows: list[dict[str, Any]] = []
    for record in selected_records:
        image = transform(Image.open(record.image_path).convert("RGB"))
        mask = cache["masks"][file_to_index[record.file_name]]
        output, gradcam = gradcam_from_image_model(model, image, device)
        rows.append(
            export_sample(
                run_dir=run_out,
                run_key=run_key,
                record=record,
                label=record.label,
                mask=mask,
                output=output,
                gradcam=gradcam,
                best_threshold=float(result["test"]["best_threshold"]),
                image_path=record.image_path,
                export_size=args.image_size,
            )
        )
    write_rows(run_out / "samples.csv", rows)
    return summarize_rows(run_key, "ok", run_out, rows)


def summarize_rows(run_key: str, status: str, run_out: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    def mean(key: str) -> float:
        return float(np.mean([row[key] for row in rows])) if rows else 0.0

    return {
        "run": run_key,
        "status": status,
        "path": str(run_out),
        "n_samples": len(rows),
        "mean_attention_iou_best_threshold": mean("attention_iou_best_threshold"),
        "mean_gradcam_iou_best_threshold": mean("gradcam_iou_best_threshold"),
    }


def write_readme(path: Path, manifest: list[dict[str, Any]]) -> None:
    ok = [item for item in manifest if item["status"] == "ok"]
    missing = [item for item in manifest if item["status"] != "ok"]
    lines = [
        "# Explanation Artifacts",
        "",
        "Each run directory contains:",
        "",
        "- `samples.csv`: per-sample probabilities and IoU for model attention and Grad-CAM-style token maps",
        "- `heatmaps/*.npz`: normalized attention, Grad-CAM, mask, label, probability, and threshold arrays",
        "- `overlays_attention/*.png`: attention heatmap over the source tile with green mask contour",
        "- `overlays_gradcam/*.png`: Grad-CAM-style heatmap over the source tile with green mask contour",
        "",
        f"Completed runs: {len(ok)}",
        f"Skipped runs: {len(missing)}",
        "",
    ]
    if missing:
        lines.extend(["Skipped runs:", ""])
        lines.extend(f"- `{item['run']}`: {item['status']}" for item in missing)
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = auto_device()
    ensure_dir(args.output_dir)
    records, _, _ = build_records(args.data_root, args.split_seed)
    selected = split_records(records, args.split, args.max_samples)
    records_by_name = {record.file_name: record for record in records}

    manifest: list[dict[str, Any]] = []
    if args.include_frozen:
        frozen_summary = json.load((args.frozen_dir / "summary.json").open("r", encoding="utf-8"))
        for result in frozen_summary:
            manifest.append(export_frozen_run(result, records_by_name, selected, args, device))
    if args.include_finetune and (args.finetune_dir / "summary.json").exists():
        finetune_summary = json.load((args.finetune_dir / "summary.json").open("r", encoding="utf-8"))
        for result in finetune_summary:
            manifest.append(export_finetune_run(result, selected, args, device))

    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    write_readme(args.output_dir / "README.md", manifest)
    print(f"wrote {args.output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
