# MIL experiment package

Standalone code for weakly supervised MIL localization experiments, LoRA adaptation, and dense-mask upper-bound comparisons.

## Layout

- `mil/encoder_adapters.py`: cached/online `FrozenEncoder`, `LoRAEncoder`, and normalized encoder outputs.
- `mil/heads.py`: `ABMIL`, `TransMIL`, `PatchSeg`, and `DPTHead`.
- `mil/projectors.py`: learned `Projector("nce")` and `Projector("lejepa")` regularizers.
- `mil/tasks.py`: MIL and segmentation loss/metric policies.
- `mil/trainer.py`: shared optimization, evaluation, and adapter-checkpoint loop.
- `mil/train*.py`: dataset/cache preparation and thin experiment CLI orchestration.
- `scripts/run_frozen.sh`: cached-feature frozen-backbone MIL grid.
- `scripts/run_online_frozen.sh`: frozen backbone through the same online runner used by LoRA.
- `scripts/run_parallel.py`: automatic, memory-aware multi-GPU job scheduler.
- `scripts/run_lora.sh`: LoRA rank-4 and rank-8 grid.
- `scripts/run_upperbound.sh`: dense-mask patchseg/DPT reference grid.
- `scripts/setup_models.sh`: official EUPE/TIPSv2 repositories and required weights.
- `scratch.sh`: every pretrained backbone/head combination with a freshly initialized, untrained head.
- `analysis/analyze_regimes.py`: matched regime/backbone/head analysis.
- `experiment_results.json`: single generated package containing every completed run and analysis.
- `EXPERIMENT_MATRIX.md`: valid comparison blocks and metric definition.

The extracted experiment dataset is versioned under `data/extracted/`. Generated checkpoints, pretrained weights, and reports remain excluded from git.

## Setup

```bash
uv sync --dev
```

The dataset is already included. `run_exp.sh` automatically clones the official
[EUPE](https://github.com/facebookresearch/EUPE) and
[TIPSv2](https://github.com/google-deepmind/tips) repositories and downloads only
the ViT-B checkpoints used by this project into:

```text
base_models/
```

The other timm backbones download their pretrained weights on first use. EUPE weights
are distributed under Meta's FAIR Noncommercial Research License; review the official
repository license before running the downloader.

## Run experiments

Run the complete reproducible pipeline—environment sync, enabled regimes, and analysis—with:

```bash
./run_exp.sh
```

The default experiment seed order is `42 24 12` for Frozen and Upperbound-Frozen.
MIL-LoRA and Upperbound-LoRA use representative seed `42` only. Online Frozen is disabled by default. Dataset membership is deliberately independent
of those seeds: overlapping tiles are first joined into spatial components, then
whole components are assigned to train/validation/test with `SPLIT_SEED=1234`.
This produces 149/31/33 samples on the included dataset, keeps both labels in every
split, and guarantees that no source-image pixels are shared across splits.
Validation/test loaders never shuffle. Override experiment
seeds with `SEEDS`, for example `SEEDS="42" ./run_exp.sh`.

## Composable training API

The CLI runners build the same public components that can be assembled directly:

```python
from mil import DPTHead, FrozenEncoder, Projector, Trainer

trainer = Trainer(
    FrozenEncoder.cached,
    lambda: DPTHead(
        input_dim=768,
        grid_size=(16, 16),
        output_size=(256, 256),
    ),
    projector=None,
    seed=42,
)
```

Use `lambda: LoRAEncoder("dinov3", rank=4)` instead of `FrozenEncoder.cached`
for online LoRA adaptation. Components are factories so `seed` is applied before
their initialization. Weak MIL heads accept `lambda: Projector("nce")` or
`lambda: Projector("lejepa")`; segmentation heads deliberately reject a projector.

Compatible completed runs are reused by default (`SKIP_COMPLETED=1`). Set
`SKIP_COMPLETED=0` to force every enabled run to retrain. Compatibility includes
the seed, fixed split, epoch count, batch size, scheduler, and implementation
version; old InfoNCE and pre-fix DPT results are therefore retrained automatically.

Each runner starts Python with a fixed hash seed, deterministic cuBLAS workspace,
single-threaded CPU math, TF32 disabled, and strict PyTorch deterministic algorithms.
Model components are initialized only after seeding, and every DataLoader has an
explicit generator and worker seeding function. Metrics record the software/CUDA
versions, GPU identity/capability, deterministic settings, and official-model pins.
`scripts/setup_models.sh` checks out fixed EUPE/TIPSv2 commits and verifies both
downloaded checkpoints by SHA-256; a dirty official source checkout is never reset.

All regimes use the same actual and effective training batch size: `8` and `8`
(`TRAIN_BATCH_SIZE=8`, no gradient accumulation). NCE is evaluated in two variants:
`nce` uses the same seed-dependent random, no-replacement epoch shuffle as the
other objectives, while `nce_balanced` uses exactly 4 negative and 4 positive bags
per mini-batch. The balanced variant preserves 16 updates per epoch and therefore
draws 64 examples per class; it resamples the minority class between batches and
epochs. Both variants sample exactly 128 negative patch tokens per active batch for
every backbone. Selected patch features pass through a learned 512→512→128
projection head; each high-attention positive patch is paired with a different
high-attention patch from the same positive bag and competes against the 128
projected negative-bag patches using one-positive InfoNCE. The image/bag is the
underlying sample; multi-view image augmentation is not required for this pair
definition. The sampling scheme,
class draws, CE/InfoNCE losses, and NCE activation
fraction are stored in each run's metrics.

`run_exp.sh` queries `nvidia-smi` and dispatches jobs to every visible
GPU. Frozen feature/cache jobs also prepare a versioned DPT cache containing four
normalized ViT intermediate layers and their actual CLS tokens. The official TIPSv2
DPT reassemble/fusion decoder consumes these four distinct feature levels; 12-block
ViTs use fixed taps `[2,5,8,11]` and the 23-block PE-Lang uses `[5,11,17,22]`.
SigLIP has no CLS token, so it uses DPT's `ignore` readout instead of a fabricated
token. Cache jobs finish first; then LoRA and upper-bound jobs share
the GPU pool. High-memory TIPSv2/PE-Lang LoRA jobs and the PE-Lang feature cache
require a GPU with at least 40 GB and are therefore routed to RTX 6000 Ada devices, while an RTX 3090 continues
with lower-memory jobs. A stable hash of the complete job identity chooses one
compatible physical GPU, so process completion timing cannot silently change the
GPU used by a run. If a 3090 job reports CUDA OOM, it is retried once on a
deterministically selected larger-memory GPU.
Per-job logs are written under `logs/parallel/`.

The default plan contains 350 completed model runs: 168 Frozen Cached, 112 LoRA,
42 Upperbound-Frozen, and 28 Upperbound-LoRA. The scheduler groups these into 7 backbone-level frozen jobs
followed by 35 stably assigned backbone/seed LoRA and Upperbound jobs.

Limit scheduling to selected physical GPU indices when needed:

```bash
MIL_GPU_IDS="0,1,2" ./run_exp.sh
```

Inspect the detected GPUs and complete job plan without starting training:

```bash
uv run python scripts/run_parallel.py --dry-run
```

To run one regime at a time, review `configs/default.env`, then use:

```bash
./scripts/run_frozen.sh
./scripts/run_upperbound.sh
./scripts/run_lora.sh
```

To measure the random-initialization baseline without a single optimizer step, run:

```bash
./scratch.sh
```

This evaluates all 7 pretrained frozen encoders with all 4 heads (`abmil`,
`transmil`, `patchseg`, and `dpt`) on the unshuffled train, validation, and test
splits. The 28 combinations are written together to `scratch_random.yml`.
Override the initialization seed with `SCRATCH_SEED` or narrow the same shared
`BACKBONES`, `MIL_HEADS`, and `DENSE_HEADS` variables used by the other runners.

For a matched frozen-versus-LoRA runner comparison:

```bash
RUN_ONLINE_FROZEN=1 ./run_exp.sh
```

Every setting can be overridden as an environment variable without editing the runner. For example:

```bash
BACKBONES="tipsv2 dinov3" MIL_HEADS="abmil" LORA_SEED="42" ./scripts/run_lora.sh
```

Changing `FINETUNE_BATCH_SIZE` or `FINETUNE_GRAD_ACCUM_STEPS` breaks the default
matched-batch protocol and should be reported as a separate experiment.

## Analyze

After the expected output directories exist:

```bash
./scripts/analyze_regimes.sh
```

The analysis uses positive-sample test pixel IoU at the validation-selected threshold.
It writes reviewable CSV summaries to `analysis/outputs/` and packages every run's
complete metrics/history plus the cross-regime analysis into the single top-level
`experiment_results.json` file. Checkpoints and feature tensors are not embedded.

## Test

```bash
uv run pytest -q
```
