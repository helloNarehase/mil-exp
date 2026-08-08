"""Backward-compatible imports for the head module.

New code should import concrete heads from :mod:`mil.heads`.
"""

from .heads import (
    DPT_IMPLEMENTATION_VERSION,
    ABMIL,
    ABMILHead,
    DPTHead,
    DPTSegHead,
    Head,
    PatchSeg,
    PatchSegHead,
    TransMIL,
    TransMILHead,
    build_head,
    build_seg_head,
)

__all__ = [
    "DPT_IMPLEMENTATION_VERSION",
    "Head",
    "ABMIL",
    "TransMIL",
    "PatchSeg",
    "DPTHead",
    "ABMILHead",
    "TransMILHead",
    "PatchSegHead",
    "DPTSegHead",
    "build_head",
    "build_seg_head",
]
