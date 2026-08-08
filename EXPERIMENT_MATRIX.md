# Experiment matrix

The comparison is hierarchical because the head definitions are nested inside the supervision regime.

| Regime | Supervision | Backbone state | Compatible heads | Repeated seeds |
|---|---|---|---|---:|
| `fz` | image labels | frozen, cached features | ABMIL, TransMIL | 3: 42, 24, 12 |
| `online-frozen` (optional, default off) | image labels | frozen, online runner | ABMIL, TransMIL | 3: 42, 24, 12 |
| `lora4`, `lora8` | image labels | LoRA adapters | ABMIL, TransMIL | 3: 42, 24, 12 |
| `upperbound` | dense masks | frozen feature encoder | patchseg, DPT | 3: 42, 24, 12 |

DPT uses four normalized backbone intermediates and their actual CLS tokens. The
fixed layer taps are `[2,5,8,11]` for 12-block ViTs and `[5,11,17,22]` for the
23-block PE-Lang encoder; they are not tuned per dataset or seed. Backbones with a
CLS token use the DPT `project` readout. SigLIP has no CLS token and therefore uses
the decoder's `ignore` readout without fabricating one. PatchSeg continues to use
only the final patch-token grid.

Primary endpoint: positive-sample test pixel IoU at the pixel threshold selected on validation.

All rows use the same stratified 60/20/20 train/validation/test membership generated
once from split seed `1234`. The repeated seeds affect model initialization, training
shuffle, augmentation, and optimization only; they never change validation or test membership.

The training mini-batch and effective batch are both 8 in every regime. `nce` uses
the standard seed-dependent random shuffle without replacement. `nce_balanced`
uses 4 negative and 4 positive bags in every batch, with 64 draws per class across
16 updates per epoch. Each active NCE evaluation uses a fixed budget of 128 negative
tokens regardless of backbone token-grid size. A learned 128-dimensional projection
head maps patch features before a one-positive InfoNCE objective: another selected
patch from the same positive bag is the key, and negative-bag patches are negatives.
Report both variants separately;
the balanced variant changes class exposure and is an explicit sampling ablation.

Do not pool ABMIL/TransMIL with patchseg/DPT as one common `head` factor. Compare heads within their compatible regime, then compare backbones and objectives inside that block. For LoRA-versus-frozen analysis, match backbone, MIL head, objective, and seed.
