from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import torch
from torch import nn

from .checkpoints import adapter_state_dict, load_adapter_state_dict, save_epoch_adapter, write_checkpoint_index
from .encoder_adapters import EncoderAdapter
from .heads import Head
from .projectors import Projector
from .tasks import MILTask, SegmentationTask, Step, Task, move_batch
from .utils import auto_device, seed_everything


DEFAULT_THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
Component = TypeVar("Component", bound=nn.Module)
ComponentFactory = Callable[[], Component]


class ExperimentModel(nn.Module):
    """Pure composition of an encoder strategy, task head, and optional projector."""

    def __init__(self, encoder: EncoderAdapter, head: Head, projector: Projector | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head
        # Keep the historical name so adapter checkpoints remain easy to identify.
        self.auxiliary_projector = projector

    @property
    def projector(self) -> Projector | None:
        return self.auxiliary_projector

    def forward(self, batch: dict[str, Any] | torch.Tensor) -> dict[str, torch.Tensor]:
        if isinstance(batch, torch.Tensor):
            batch = {"image": batch}
        encoded = self.encoder(batch, self.head.feature_kind)
        return self.head.forward_encoded(encoded)


@dataclass(frozen=True)
class OptimizerConfig:
    head_lr: float = 3e-4
    encoder_lr: float = 1e-4
    weight_decay: float = 1e-4
    scheduler: str = "cosine"
    grad_accum_steps: int = 1


@dataclass
class FitResult:
    history: list[dict[str, Any]]
    best_epoch: int
    best_validation: dict[str, float]
    test: dict[str, float]
    checkpoint_selection: str


class Trainer:
    """Task-agnostic trainer for composable MIL experiments.

    Components are zero-argument factories so the seed is applied before their
    initialization: ``Trainer(FrozenEncoder.cached, lambda: DPTHead(...))``.
    """

    def __init__(
        self,
        encoder: ComponentFactory[EncoderAdapter],
        head: ComponentFactory[Head],
        projector: ComponentFactory[Projector] | None = None,
        *,
        seed: int = 42,
        device: torch.device | None = None,
        task: Task | None = None,
        grid_size: tuple[int, int] | None = None,
        thresholds: list[float] | None = None,
        optimizer: OptimizerConfig | None = None,
    ) -> None:
        seed_everything(seed)
        self.seed = seed
        self.device = device or auto_device()
        encoder_module = self._create_component("encoder", encoder, EncoderAdapter)
        head_module = self._create_component("head", head, Head)
        projector_module = (
            None if projector is None else self._create_component("projector", projector, Projector)
        )
        if projector_module is not None and head_module.task_type != "mil":
            raise ValueError("Projector is only valid for ABMIL/TransMIL heads.")
        self.model = ExperimentModel(encoder_module, head_module, projector_module).to(self.device)
        self.task = task or self._default_task(head_module, grid_size, thresholds or DEFAULT_THRESHOLDS)
        self.config = optimizer or OptimizerConfig()
        if self.config.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be at least one.")

    @staticmethod
    def _create_component(
        name: str,
        factory: ComponentFactory[Component],
        expected_type: type[Component],
    ) -> Component:
        if isinstance(factory, nn.Module) or not callable(factory):
            raise TypeError(
                f"Trainer {name} must be a zero-argument factory so seed controls initialization."
            )
        component = factory()
        if not isinstance(component, expected_type):
            raise TypeError(f"Trainer {name} factory returned {type(component)!r}, expected {expected_type!r}.")
        return component

    @staticmethod
    def _default_task(
        head: Head,
        grid_size: tuple[int, int] | None,
        thresholds: list[float],
    ) -> Task:
        if head.task_type == "segmentation":
            return SegmentationTask(head.target_key, thresholds)
        if grid_size is None:
            raise ValueError("MIL heads require grid_size when no explicit MILTask is supplied.")
        return MILTask(grid_size, thresholds)

    def build_optimizer(self) -> torch.optim.Optimizer:
        encoder_parameters = [parameter for parameter in self.model.encoder.parameters() if parameter.requires_grad]
        task_parameters = [
            parameter
            for name, parameter in self.model.named_parameters()
            if not name.startswith("encoder.") and parameter.requires_grad
        ]
        groups: list[dict[str, Any]] = []
        if encoder_parameters:
            groups.append({"params": encoder_parameters, "lr": self.config.encoder_lr})
        if task_parameters:
            groups.append({"params": task_parameters, "lr": self.config.head_lr})
        if not groups:
            raise RuntimeError("Trainer received no trainable parameters.")
        return torch.optim.AdamW(groups, weight_decay=self.config.weight_decay)

    def fit(
        self,
        train_loader: Any,
        val_loader: Any,
        test_loader: Any,
        *,
        epochs: int,
        run_dir: Path,
        checkpoint_metadata: dict[str, Any],
        on_epoch: Callable[[int, dict[str, float], dict[str, float], float], None] | None = None,
    ) -> FitResult:
        optimizer = self.build_optimizer()
        scheduler = self._build_scheduler(optimizer, epochs)
        history: list[dict[str, Any]] = []
        checkpoint_rows: list[dict[str, Any]] = []
        best_value = float("inf") if self.task.selection_mode == "min" else -float("inf")
        best_epoch = 0
        best_state: dict[str, torch.Tensor] | None = None

        for epoch in range(1, epochs + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            train_metrics = self.train_epoch(train_loader, optimizer)
            validation = self.task.evaluate(self.model, val_loader, self.device)
            if scheduler is not None:
                scheduler.step()
            row = {
                "epoch": epoch,
                "lr": current_lr,
                **{f"train_{key}": value for key, value in train_metrics.items()},
                **{f"val_{key}": value for key, value in validation.items()},
            }
            history.append(row)
            selection_value = self.task.selection_value(validation)
            checkpoint_path = save_epoch_adapter(
                run_dir,
                epoch,
                self.model,
                checkpoint_metadata,
                {"val_loss": validation["loss"], self.task.selection_metric: selection_value},
            )
            checkpoint_rows.append(
                {
                    "epoch": epoch,
                    "path": str(checkpoint_path.relative_to(run_dir)),
                    self.task.selection_metric: selection_value,
                }
            )
            improved = selection_value < best_value if self.task.selection_mode == "min" else selection_value > best_value
            if improved:
                best_value = selection_value
                best_epoch = epoch
                best_state = adapter_state_dict(self.model)
            if on_epoch is not None:
                on_epoch(epoch, train_metrics, validation, current_lr)

        if best_state is None:
            raise RuntimeError("Training completed without producing a checkpoint.")
        load_adapter_state_dict(self.model, best_state)
        selection_name = f"val_{self.task.selection_metric}_{self.task.selection_mode}"
        write_checkpoint_index(run_dir, checkpoint_rows, best_epoch, selection_name)
        validation = self.task.evaluate(self.model, val_loader, self.device)
        test = self.task.evaluate(self.model, test_loader, self.device)
        self.task.finalize_test(validation, test)
        return FitResult(history, best_epoch, validation, test, selection_name)

    def train_epoch(self, loader: Any, optimizer: torch.optim.Optimizer) -> dict[str, float]:
        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        totals: dict[str, float] = {}
        weights: dict[str, float] = {}
        num_batches = len(loader)
        for batch_index, raw_batch in enumerate(loader, start=1):
            batch = move_batch(raw_batch, self.device)
            output = self.model(batch)
            step = self.task.training_step(output, batch, self.model.projector)
            window_start = ((batch_index - 1) // self.config.grad_accum_steps) * self.config.grad_accum_steps
            window_size = min(self.config.grad_accum_steps, num_batches - window_start)
            (step.loss / window_size).backward()
            if batch_index % self.config.grad_accum_steps == 0 or batch_index == num_batches:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            self._accumulate(totals, weights, step)
        return {key: totals[key] / weights[key] for key in totals}

    @staticmethod
    def _accumulate(totals: dict[str, float], weights: dict[str, float], step: Step) -> None:
        for key, value in step.metrics.items():
            weight = 1.0 if key == "nce_active_fraction" else float(step.batch_size)
            totals[key] = totals.get(key, 0.0) + value * weight
            weights[key] = weights.get(key, 0.0) + weight

    def _build_scheduler(
        self,
        optimizer: torch.optim.Optimizer,
        epochs: int,
    ) -> torch.optim.lr_scheduler.LRScheduler | None:
        if self.config.scheduler == "none":
            return None
        if self.config.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if self.config.scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.1)
        raise ValueError(f"Unknown scheduler: {self.config.scheduler}")
