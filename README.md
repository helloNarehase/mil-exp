# MIL experiment package

Standalone code for weakly supervised MIL localization experiments, LoRA adaptation, and dense-mask upper-bound comparisons.

## Layout

- `mil/`: training, evaluation, model, encoder, metric, and reporting modules.
- `scripts/run_frozen.sh`: cached-feature frozen-backbone MIL grid.
- `scripts/run_online_frozen.sh`: frozen backbone through the same online runner used by LoRA.
- `scripts/run_parallel.py`: automatic, memory-aware multi-GPU job scheduler.
- `scripts/run_lora.sh`: LoRA rank-4 and rank-8 grid.
- `scripts/run_upperbound.sh`: dense-mask patchseg/DPT reference grid.
- `scripts/setup_models.sh`: official EUPE/TIPSv2 repositories and required weights.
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

The default experiment seed order is `42 24 12` for frozen, upper-bound, and
both LoRA ranks. Online Frozen is disabled by default. Dataset membership is deliberately independent
of those seeds: train/validation/test use one stratified split generated with
`SPLIT_SEED=1234`, and validation/test loaders never shuffle. Override experiment
seeds with `SEEDS`, for example `SEEDS="42" ./run_exp.sh`.

Compatible completed runs are reused by default (`SKIP_COMPLETED=1`). Set
`SKIP_COMPLETED=0` to force every enabled run to retrain. Compatibility includes
the seed, fixed split, epoch count, batch size, scheduler, and implementation
version; old InfoNCE and pre-fix DPT results are therefore retrained automatically.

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

`run_exp.sh` queries `nvidia-smi` and dynamically dispatches jobs to every visible
GPU. Frozen feature/cache jobs also prepare a versioned DPT cache containing four
normalized ViT intermediate layers and their actual CLS tokens. The official TIPSv2
DPT reassemble/fusion decoder consumes these four distinct feature levels; 12-block
ViTs use fixed taps `[2,5,8,11]` and the 23-block PE-Lang uses `[5,11,17,22]`.
SigLIP has no CLS token, so it uses DPT's `ignore` readout instead of a fabricated
token. Cache jobs finish first; then LoRA and upper-bound jobs share
the GPU pool. High-memory TIPSv2/PE-Lang LoRA jobs and the PE-Lang feature cache
require a GPU with at least 40 GB and are therefore routed to RTX 6000 Ada devices, while an RTX 3090 continues
with lower-memory jobs. Faster GPUs receive the next compatible job whenever they
finish. If a 3090 job reports CUDA OOM, it is retried once on a larger-memory GPU.
Per-job logs are written under `logs/parallel/`.

The default plan contains 546 completed model runs: 168 Frozen Cached, 336 LoRA,
and 42 Upperbound. The scheduler groups these into 7 backbone-level frozen jobs
followed by 42 dynamically assigned backbone/seed LoRA and Upperbound jobs.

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

For a matched frozen-versus-LoRA runner comparison:

```bash
RUN_ONLINE_FROZEN=1 ./run_exp.sh
```

Every setting can be overridden as an environment variable without editing the runner. For example:

```bash
BACKBONES="tipsv2 dinov3" MIL_HEADS="abmil" LORA_SEEDS="12 22 32 42 52" ./scripts/run_lora.sh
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
