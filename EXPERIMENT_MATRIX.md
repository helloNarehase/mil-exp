# Experiment matrix

The comparison is hierarchical because the head definitions are nested inside the supervision regime.

| Regime | Supervision | Backbone state | Compatible heads | Repeated seeds |
|---|---|---|---|---:|
| `fz` | image labels | frozen, cached features | ABMIL, TransMIL | 5 |
| `online-frozen` | image labels | frozen, online runner | ABMIL, TransMIL | configurable |
| `lora4`, `lora8` | image labels | LoRA adapters | ABMIL, TransMIL | currently 1 |
| `upperbound` | dense masks | frozen feature encoder | patchseg, DPT | 5 |

Primary endpoint: positive-sample test pixel IoU at the pixel threshold selected on validation.

Do not pool ABMIL/TransMIL with patchseg/DPT as one common `head` factor. Compare heads within their compatible regime, then compare backbones and objectives inside that block. For LoRA-versus-frozen analysis, match backbone, MIL head, objective, and seed.
