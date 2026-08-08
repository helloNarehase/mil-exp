from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mil.checkpoints import best_adapter_checkpoint, load_adapter_checkpoint, load_adapter_state_dict
from mil.data import build_mask_by_image, build_records
from mil.metrics import binary_iou, minmax_normalize
from mil.models import build_seg_head
from mil.train import ensure_pixel_masks_in_cache
from mil.utils import ensure_dir, project_root


ROOT = project_root()
OUT = ensure_dir(ROOT / "outputs_pixel_mask_eval")
FIG = ensure_dir(ROOT / "figures")
ENCODER = "tipsv2"
SEED = 42
THRESHOLD = 0.50
IMG_SIZE = 448


def mask_edges(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    center = padded[1:-1, 1:-1]
    neighbors = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return center & ~neighbors


def resize_array(array: np.ndarray, size: tuple[int, int], mode: int) -> np.ndarray:
    image = Image.fromarray(array)
    return np.asarray(image.resize((size[1], size[0]), mode))


def load_rgb(path: Path, output_size: tuple[int, int] = (320, 320)) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image.resize((output_size[1], output_size[0]), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def overlay_gt(image_path: Path, gt_mask: np.ndarray) -> np.ndarray:
    rgb = load_rgb(image_path)
    gt = resize_array(gt_mask.astype(np.uint8) * 255, rgb.shape[:2], Image.Resampling.NEAREST) > 0
    out = rgb.copy()
    out[gt] = out[gt] * 0.55 + np.array([0.0, 0.95, 0.25]) * 0.45
    out[mask_edges(gt)] = np.array([1.0, 0.05, 0.05])
    return np.clip(out, 0.0, 1.0)


def overlay_prediction(image_path: Path, gt_mask: np.ndarray, heatmap: np.ndarray, threshold: float) -> np.ndarray:
    rgb = load_rgb(image_path)
    gt = resize_array(gt_mask.astype(np.uint8) * 255, rgb.shape[:2], Image.Resampling.NEAREST) > 0
    heat = resize_array((np.clip(heatmap, 0, 1) * 255).astype(np.uint8), rgb.shape[:2], Image.Resampling.BILINEAR)
    heat = heat.astype(np.float32) / 255.0
    pred = heat >= threshold

    out = rgb.copy()
    red = np.stack([heat, np.zeros_like(heat), 1.0 - heat], axis=-1)
    out = out * 0.70 + red * 0.30
    out[mask_edges(pred)] = np.array([1.0, 0.1, 0.85])
    out[mask_edges(gt)] = np.array([0.0, 1.0, 0.15])
    return np.clip(out, 0.0, 1.0)


def save_sheet(rows: list[dict[str, object]], path: Path, *, mode: str, cols: int = 4) -> None:
    if not rows:
        return
    rows = rows[: min(len(rows), 20)]
    ncols = cols
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.35 * ncols, 3.35 * nrows))
    axes_array = np.atleast_1d(axes).reshape(nrows, ncols)
    for ax in axes_array.ravel():
        ax.axis("off")
    for ax, row in zip(axes_array.ravel(), rows):
        if mode == "gt":
            image = overlay_gt(Path(row["image_path"]), row["gt_mask"])
            title = f"{row['split']} | area {row['area_frac']:.4f} | anns {row['annotation_count']}"
        else:
            image = overlay_prediction(Path(row["image_path"]), row["gt_mask"], row["heatmap"], THRESHOLD)
            title = f"IoU {row['dpt_iou']:.3f} | area {row['area_frac']:.4f} | anns {row['annotation_count']}"
        ax.imshow(image)
        ax.set_title(title, fontsize=8, pad=3)
        ax.text(
            0.01,
            0.01,
            str(row["file_name"]),
            transform=ax.transAxes,
            fontsize=7,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.6, "pad": 2, "edgecolor": "none"},
            va="bottom",
            ha="left",
        )
    fig.tight_layout(pad=0.7)
    fig.savefig(path.with_suffix(".png"), dpi=220)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def main() -> None:
    records, coco, split_source = build_records(ROOT / "data", SEED)
    records_by_name = {record.file_name: record for record in records}
    masks_by_image = build_mask_by_image(coco)
    anns_by_img: dict[int, list[dict[str, object]]] = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_img[int(ann["image_id"])].append(ann)

    cache_path = ROOT / "outputs" / "features" / f"{ENCODER}_img{IMG_SIZE}_seed{SEED}.pt"
    run_dir = ROOT / "outputs_upperbound" / "runs" / f"{ENCODER}_dpt_frozen_seed{SEED}"
    checkpoint = (
        best_adapter_checkpoint(run_dir)
        if (run_dir / "checkpoint_index.json").exists()
        else ROOT / "outputs_upperbound_dpt_mask" / "runs" / f"{ENCODER}_dpt_seed{SEED}" / "best_seg_head.pt"
    )
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    cache = ensure_pixel_masks_in_cache(cache, ROOT / "data", SEED, cache_path=None)

    model = build_seg_head(
        "dpt",
        input_dim=int(cache["feature_dim"]),
        grid_size=tuple(cache["grid_size"]),
        output_size=tuple(cache["mask_size"]),
    )
    load_adapter_state_dict(model, load_adapter_checkpoint(checkpoint))
    model.eval()

    per_sample_rows: list[dict[str, object]] = []
    visual_rows: list[dict[str, object]] = []
    with torch.no_grad():
        for idx, file_name in enumerate(cache["file_names"]):
            record = records_by_name[file_name]
            if record.split != "test":
                continue
            logits = model(cache["features"][idx : idx + 1].float())["seg_logits"]
            heatmap = minmax_normalize(torch.sigmoid(logits))[0].cpu()
            gt_pixel = cache["pixel_masks"][idx].bool().cpu()
            pred = heatmap >= THRESHOLD
            dpt_iou = float(binary_iou(pred[None], gt_pixel[None]).item())
            gt_mask = masks_by_image[record.image_id].astype(bool)
            row = {
                "file_name": file_name,
                "image_path": str(record.image_path),
                "image_id": record.image_id,
                "split": record.split,
                "label": record.label,
                "area_frac": float(gt_mask.mean()),
                "mask_pixels": int(gt_mask.sum()),
                "annotation_count": len(anns_by_img[record.image_id]),
                "dpt_iou": dpt_iou,
                "gt_mask": gt_mask,
                "heatmap": heatmap.numpy(),
            }
            visual_rows.append(row)
            per_sample_rows.append({key: value for key, value in row.items() if key not in {"gt_mask", "heatmap"}})

    csv_path = OUT / "dpt_tipsv2_pixel_per_sample_iou.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "file_name",
            "image_id",
            "split",
            "label",
            "area_frac",
            "mask_pixels",
            "annotation_count",
            "dpt_iou",
            "image_path",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_sample_rows)

    positives = [row for row in visual_rows if row["label"] == 1]
    tiny = sorted(positives, key=lambda row: row["area_frac"])[:20]
    worst_dpt = sorted(positives, key=lambda row: row["dpt_iou"])[:20]
    save_sheet(tiny, FIG / "mask_audit_tiny_positive_masks", mode="gt", cols=5)
    save_sheet(worst_dpt, FIG / "mask_audit_dpt_worst_test", mode="pred", cols=4)

    ious = np.asarray([row["dpt_iou"] for row in positives], dtype=np.float64)
    areas = np.asarray([row["area_frac"] for row in positives], dtype=np.float64)
    corr = float(np.corrcoef(areas, ious)[0, 1]) if len(ious) > 1 else float("nan")
    lines = [
        "# Mask Location Noise Audit",
        "",
        f"Split source: `{split_source}`",
        f"Model: `{checkpoint}`",
        f"Feature cache: `{cache_path}`",
        f"DPT threshold: `{THRESHOLD:.2f}`",
        "",
        "This audit targets the user's hypothesis: the bag-level label can be correct while the lesion location mask is noisy or imprecise.",
        "",
        "## Test Positive DPT-vs-Mask Summary",
        "",
        f"- n_pos: {len(positives)}",
        f"- mean IoU: {ious.mean():.4f}",
        f"- median IoU: {np.median(ious):.4f}",
        f"- p10 IoU: {np.quantile(ious, 0.10):.4f}",
        f"- corr(mask area frac, IoU): {corr:.4f}",
        "",
        "## Visual Audit Files",
        "",
        f"- Tiny positive masks: `{FIG / 'mask_audit_tiny_positive_masks.png'}`",
        f"- Worst DPT/GT overlap: `{FIG / 'mask_audit_dpt_worst_test.png'}`",
        f"- Per-sample CSV: `{csv_path}`",
        "",
        "Legend for worst-overlap sheet: green edge = GT mask, magenta edge = DPT prediction at threshold, red/blue wash = DPT heatmap.",
        "",
        "## Worst Test Positive Samples By DPT IoU",
        "",
        "| File | IoU | Area frac | Pixels | Annotations |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in worst_dpt[:20]:
        lines.append(
            f"| `{row['file_name']}` | {row['dpt_iou']:.4f} | {row['area_frac']:.5f} | "
            f"{row['mask_pixels']} | {row['annotation_count']} |"
        )
    lines.extend(["", "## Tiny Positive Masks", "", "| File | Area frac | Pixels | Annotations |", "| --- | ---: | ---: | ---: |"])
    for row in tiny:
        lines.append(
            f"| `{row['file_name']}` | {row['area_frac']:.5f} | {row['mask_pixels']} | {row['annotation_count']} |"
        )
    (OUT / "mask_location_noise_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"wrote {csv_path}")
    print(f"wrote {OUT / 'mask_location_noise_audit.md'}")
    print(f"wrote {FIG / 'mask_audit_tiny_positive_masks.png'}")
    print(f"wrote {FIG / 'mask_audit_dpt_worst_test.png'}")


if __name__ == "__main__":
    main()
