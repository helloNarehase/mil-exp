from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from .metrics import best_threshold, threshold_iou
from .projectors import Projector


@dataclass
class Step:
    loss: torch.Tensor
    metrics: dict[str, float]
    batch_size: int


class Task:
    selection_metric: str
    selection_mode: Literal["min", "max"]

    def training_step(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, Any],
        projector: Projector | None,
    ) -> Step:
        raise NotImplementedError

    def evaluate(self, model: nn.Module, loader: Any, device: torch.device) -> dict[str, float]:
        raise NotImplementedError

    def selection_value(self, metrics: dict[str, float]) -> float:
        return metrics[self.selection_metric]

    def finalize_test(self, validation: dict[str, float], test: dict[str, float]) -> None:
        return None


class MILTask(Task):
    selection_metric = "loss"
    selection_mode = "min"

    def __init__(
        self,
        grid_size: tuple[int, int],
        thresholds: list[float],
        label_smoothing: float = 0.2,
    ) -> None:
        self.grid_size = grid_size
        self.thresholds = thresholds
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def training_step(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, Any],
        projector: Projector | None,
    ) -> Step:
        labels = batch["label"]
        ce_loss = self.criterion(output["logits"], labels)
        regularization = ce_loss.new_zeros(())
        auxiliary = {"nce_loss": 0.0, "sigreg_loss": 0.0, "nce_active_fraction": 0.0}
        if projector is not None:
            regularization, auxiliary = projector.regularization_loss(
                output["feat"], output["attention"], labels
            )
        loss = ce_loss + regularization
        accuracy = float((output["logits"].argmax(dim=1) == labels).float().mean().detach().cpu())
        return Step(
            loss,
            {
                "loss": float(loss.detach().cpu()),
                "ce_loss": float(ce_loss.detach().cpu()),
                "acc": accuracy,
                **auxiliary,
            },
            labels.numel(),
        )

    @torch.inference_mode()
    def evaluate(self, model: nn.Module, loader: Any, device: torch.device) -> dict[str, float]:
        model.eval()
        total_loss = total_correct = total = 0.0
        attentions: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        labels_out: list[torch.Tensor] = []
        pixel_masks: list[torch.Tensor] = []
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            output = model(batch)
            labels = batch["label"]
            loss = self.criterion(output["logits"], labels)
            total_loss += float(loss.detach().cpu()) * labels.numel()
            total_correct += int((output["logits"].argmax(1) == labels).sum().detach().cpu())
            total += labels.numel()
            attentions.append(output["attention"].detach().cpu().reshape(-1, *self.grid_size))
            masks.append(raw_batch["mask"].detach().cpu())
            labels_out.append(raw_batch["label"].detach().cpu())
            if "pixel_mask" in raw_batch:
                pixel_masks.append(raw_batch["pixel_mask"].detach().cpu())
        metrics = {"loss": total_loss / total, "acc": total_correct / total}
        _add_iou_metrics(metrics, torch.cat(attentions), torch.cat(masks), torch.cat(labels_out), self.thresholds)
        if pixel_masks:
            attention = F.interpolate(
                torch.cat(attentions).unsqueeze(1),
                size=pixel_masks[0].shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            pixel_metrics = threshold_iou(
                attention,
                torch.cat(pixel_masks),
                torch.cat(labels_out),
                self.thresholds,
            )
            metrics.update({f"pix_{key}": value for key, value in pixel_metrics.items()})
            threshold, iou = best_threshold(metrics, prefix="pix_iou_pos")
            metrics.update({"best_pix_threshold": threshold, "best_pix_iou_pos": iou})
        return metrics

    def finalize_test(self, validation: dict[str, float], test: dict[str, float]) -> None:
        threshold = validation["best_threshold"]
        test["val_selected_threshold"] = threshold
        test["val_selected_iou_pos"] = test[f"iou_pos@{threshold:.2f}"]
        if "best_pix_threshold" in validation:
            pixel_threshold = validation["best_pix_threshold"]
            test["val_selected_pix_threshold"] = pixel_threshold
            test["val_selected_pix_iou_pos"] = test[f"pix_iou_pos@{pixel_threshold:.2f}"]


class SegmentationTask(Task):
    selection_metric = "best_pix_iou_pos"
    selection_mode = "max"

    def __init__(
        self,
        target_key: str,
        thresholds: list[float],
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
    ) -> None:
        self.target_key = target_key
        self.thresholds = thresholds
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def training_step(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, Any],
        projector: Projector | None,
    ) -> Step:
        if projector is not None:
            raise ValueError("Segmentation heads do not accept an NCE/LeJEPA projector.")
        masks = require_target(batch, self.target_key)
        logits = output["seg_logits"]
        loss, bce, dice = segmentation_loss_components(
            logits, masks, self.bce_weight, self.dice_weight
        )
        return Step(
            loss,
            {
                "loss": float(loss.detach().cpu()),
                "bce_loss": float(bce.detach().cpu()),
                "dice_loss": float(dice.detach().cpu()),
                "pixel_acc": pixel_accuracy(logits.detach(), masks),
            },
            masks.shape[0],
        )

    @torch.inference_mode()
    def evaluate(self, model: nn.Module, loader: Any, device: torch.device) -> dict[str, float]:
        model.eval()
        totals = {"loss": 0.0, "bce_loss": 0.0, "dice_loss": 0.0, "pixel_acc": 0.0}
        total = 0
        heatmaps: list[torch.Tensor] = []
        masks_out: list[torch.Tensor] = []
        labels_out: list[torch.Tensor] = []
        pixel_masks: list[torch.Tensor] = []
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            masks = require_target(batch, self.target_key)
            logits = model(batch)["seg_logits"]
            loss, bce, dice = segmentation_loss_components(
                logits, masks, self.bce_weight, self.dice_weight
            )
            size = masks.shape[0]
            values = {
                "loss": float(loss.detach().cpu()),
                "bce_loss": float(bce.detach().cpu()),
                "dice_loss": float(dice.detach().cpu()),
                "pixel_acc": pixel_accuracy(logits, masks),
            }
            for key, value in values.items():
                totals[key] += value * size
            total += size
            heatmaps.append(torch.sigmoid(logits).detach().cpu())
            masks_out.append(raw_batch[self.target_key].detach().cpu())
            labels_out.append(raw_batch["label"].detach().cpu())
            if "pixel_mask" in raw_batch:
                pixel_masks.append(raw_batch["pixel_mask"].detach().cpu())
        metrics = {key: value / total for key, value in totals.items()}
        all_heatmaps = torch.cat(heatmaps)
        all_masks = torch.cat(masks_out)
        all_labels = torch.cat(labels_out)
        _add_iou_metrics(metrics, all_heatmaps, all_masks, all_labels, self.thresholds)
        if pixel_masks:
            all_pixel_masks = torch.cat(pixel_masks)
            if all_heatmaps.shape[1:] != all_pixel_masks.shape[1:]:
                all_heatmaps = F.interpolate(
                    all_heatmaps.unsqueeze(1),
                    size=all_pixel_masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)
            pixel_metrics = threshold_iou(all_heatmaps, all_pixel_masks, all_labels, self.thresholds)
            metrics.update({f"pix_{key}": value for key, value in pixel_metrics.items()})
            threshold, iou = best_threshold(metrics, prefix="pix_iou_pos")
            metrics.update({"best_pix_threshold": threshold, "best_pix_iou_pos": iou})
        return metrics

    def selection_value(self, metrics: dict[str, float]) -> float:
        return metrics.get("best_pix_iou_pos", metrics["best_iou_pos"])

    def finalize_test(self, validation: dict[str, float], test: dict[str, float]) -> None:
        threshold = validation.get("best_pix_threshold", validation["best_threshold"])
        prefix = "pix_iou_pos" if "best_pix_threshold" in validation else "iou_pos"
        test["val_selected_pix_threshold"] = threshold
        test["val_selected_pix_iou_pos"] = test[f"{prefix}@{threshold:.2f}"]


def segmentation_loss_components(
    logits: torch.Tensor,
    masks: torch.Tensor,
    bce_weight: float,
    dice_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target = masks.float()
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probabilities = torch.sigmoid(logits)
    dims = tuple(range(1, probabilities.ndim))
    intersection = (probabilities * target).sum(dim=dims)
    denominator = probabilities.sum(dim=dims) + target.sum(dim=dims)
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    return bce_weight * bce + dice_weight * dice, bce, dice


def pixel_accuracy(logits: torch.Tensor, masks: torch.Tensor, threshold: float = 0.5) -> float:
    return float(((torch.sigmoid(logits) >= threshold) == masks.bool()).float().mean().detach().cpu())


def require_target(batch: dict[str, Any], key: str) -> torch.Tensor:
    if key not in batch:
        raise RuntimeError(f"Batch does not contain required segmentation target '{key}'.")
    return batch[key]


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def _add_iou_metrics(
    metrics: dict[str, float],
    heatmaps: torch.Tensor,
    masks: torch.Tensor,
    labels: torch.Tensor,
    thresholds: list[float],
) -> None:
    metrics.update(threshold_iou(heatmaps, masks, labels, thresholds))
    threshold, iou = best_threshold(metrics, prefix="iou_pos")
    metrics.update({"best_threshold": threshold, "best_iou_pos": iou})
