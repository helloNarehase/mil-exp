from __future__ import annotations

import torch


def minmax_normalize(scores: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    flat = scores.flatten(start_dim=1)
    mins = flat.min(dim=1).values[:, None, None]
    maxs = flat.max(dim=1).values[:, None, None]
    return (scores - mins) / (maxs - mins + eps)


def binary_iou(pred_mask: torch.Tensor, true_mask: torch.Tensor) -> torch.Tensor:
    pred = pred_mask.bool()
    true = true_mask.bool()
    intersection = (pred & true).flatten(start_dim=1).sum(dim=1).float()
    union = (pred | true).flatten(start_dim=1).sum(dim=1).float()
    empty = union == 0
    iou = intersection / union.clamp_min(1.0)
    iou[empty] = 1.0
    return iou


def threshold_iou(
    heatmaps: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
    thresholds: list[float],
) -> dict[str, float]:
    heatmaps = minmax_normalize(heatmaps)
    masks = masks.bool()
    positive = labels == 1
    result: dict[str, float] = {}
    for threshold in thresholds:
        pred = heatmaps >= threshold
        all_iou = binary_iou(pred, masks)
        result[f"iou_all@{threshold:.2f}"] = float(all_iou.mean().cpu().item())
        if positive.any():
            result[f"iou_pos@{threshold:.2f}"] = float(all_iou[positive].mean().cpu().item())
        else:
            result[f"iou_pos@{threshold:.2f}"] = 0.0
    return result


def best_threshold(metrics: dict[str, float], prefix: str = "iou_pos") -> tuple[float, float]:
    best_t = 0.0
    best_value = -1.0
    for key, value in metrics.items():
        if not key.startswith(prefix + "@"):
            continue
        threshold = float(key.split("@", 1)[1])
        if value > best_value:
            best_t = threshold
            best_value = value
    return best_t, best_value
