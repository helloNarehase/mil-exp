"""Composable MIL baselines for rice-field lesion localization."""

from .encoder_adapters import FrozenEncoder, LoRAEncoder
from .heads import ABMIL, DPTHead, PatchSeg, TransMIL
from .projectors import Projector
from .trainer import Trainer

__all__ = [
    "Trainer",
    "FrozenEncoder",
    "LoRAEncoder",
    "DPTHead",
    "PatchSeg",
    "ABMIL",
    "TransMIL",
    "Projector",
]
