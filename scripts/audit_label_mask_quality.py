from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mil.data import build_mask_by_image, build_records, downsample_mask, resize_mask
from mil.metrics import binary_iou
from mil.utils import ensure_dir, project_root


ROOT = project_root()
OUT = ensure_dir(ROOT / "outputs_pixel_mask_eval")
FIG = ensure_dir(ROOT / "figures")


def patch_oracle_iou(mask, grid_size: tuple[int, int]) -> float:
    pixel = resize_mask(mask, mask.shape)
    patch = downsample_mask(mask, grid_size).float()[None, None]
    upsampled = F.interpolate(patch, size=tuple(pixel.shape), mode="nearest")[0, 0].bool()
    return float(binary_iou(upsampled[None], pixel[None]).item())


def main() -> None:
    records, coco, split_source = build_records(ROOT / "data", 42)
    masks = build_mask_by_image(coco)
    anns_by_img: dict[int, list[dict[str, object]]] = defaultdict(list)
    for ann in coco["annotations"]:
        anns_by_img[int(ann["image_id"])].append(ann)

    rows = []
    for record in records:
        mask = masks[record.image_id].astype(bool)
        row = {
            "file_name": record.file_name,
            "image_id": record.image_id,
            "split": record.split,
            "label": record.label,
            "has_mask": int(mask.any()),
            "mask_pixels": int(mask.sum()),
            "area_frac": float(mask.mean()),
            "annotation_count": len(anns_by_img[record.image_id]),
            "patch_oracle_iou_14x14": patch_oracle_iou(masks[record.image_id], (14, 14)),
            "patch_oracle_iou_16x16": patch_oracle_iou(masks[record.image_id], (16, 16)),
            "patch_oracle_iou_32x32": patch_oracle_iou(masks[record.image_id], (32, 32)),
        }
        rows.append(row)

    with (OUT / "label_mask_audit.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    positives = [row for row in rows if row["label"] == 1]
    lines = [
        "# Label/Mask Quality Audit",
        "",
        f"Split source: `{split_source}`",
        f"Rows: {len(rows)}",
        f"Label vs mask presence: `{dict(Counter((row['label'], bool(row['has_mask'])) for row in rows))}`",
        "",
        "## Positive Mask Area By Split",
        "",
        "| Split | n_pos | min | p10 | median | p90 | max | tiny <0.5% | large >10% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split in ("train", "val", "test"):
        split_rows = [row for row in positives if row["split"] == split]
        areas = np.asarray([row["area_frac"] for row in split_rows], dtype=np.float64)
        quantiles = np.quantile(areas, [0, 0.1, 0.5, 0.9, 1])
        lines.append(
            f"| {split} | {len(split_rows)} | {quantiles[0]:.4f} | {quantiles[1]:.4f} | "
            f"{quantiles[2]:.4f} | {quantiles[3]:.4f} | {quantiles[4]:.4f} | "
            f"{int((areas < 0.005).sum())} | {int((areas > 0.10).sum())} |"
        )

    lines.extend(
        [
            "",
            "## Patch-Grid Oracle IoU",
            "",
            "This is the IoU obtained by downsampling the GT mask to a ViT token grid and upsampling it back to pixels. It estimates the penalty from patch-grid localization alone.",
            "",
            "| Grid | train pos mean | val pos mean | test pos mean | test pos median |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for grid_key in ("patch_oracle_iou_14x14", "patch_oracle_iou_16x16", "patch_oracle_iou_32x32"):
        label = grid_key.replace("patch_oracle_iou_", "")
        means = []
        med = 0.0
        for split in ("train", "val", "test"):
            vals = [row[grid_key] for row in positives if row["split"] == split]
            means.append(float(np.mean(vals)))
            if split == "test":
                med = float(np.median(vals))
        lines.append(f"| {label} | {means[0]:.4f} | {means[1]:.4f} | {means[2]:.4f} | {med:.4f} |")

    lines.extend(["", "## Smallest Positive Masks", ""])
    lines.extend(["| Split | File | Area frac | Pixels | Annotations |", "| --- | --- | ---: | ---: | ---: |"])
    for row in sorted(positives, key=lambda item: item["area_frac"])[:20]:
        lines.append(
            f"| {row['split']} | `{row['file_name']}` | {row['area_frac']:.5f} | "
            f"{row['mask_pixels']} | {row['annotation_count']} |"
        )
    (OUT / "label_mask_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bins = np.linspace(0, 0.19, 25)
    for split, color in [("train", "#5477C4"), ("val", "#CC6F47"), ("test", "#71B436")]:
        vals = [row["area_frac"] for row in positives if row["split"] == split]
        ax.hist(vals, bins=bins, alpha=0.55, label=split, color=color)
    ax.set_title("Positive mask area distribution by split")
    ax.set_xlabel("Mask area fraction")
    ax.set_ylabel("Positive image count")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#E6E8F0")
    fig.tight_layout()
    fig.savefig(FIG / "mask_area_distribution_by_split.png", dpi=220)
    fig.savefig(FIG / "mask_area_distribution_by_split.svg")
    plt.close(fig)

    print(f"wrote {OUT / 'label_mask_audit.csv'}")
    print(f"wrote {OUT / 'label_mask_audit.md'}")
    print(f"wrote {FIG / 'mask_area_distribution_by_split.png'}")


if __name__ == "__main__":
    main()
