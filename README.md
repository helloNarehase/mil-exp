# MIL experiment package

Standalone code for weakly supervised MIL localization experiments, LoRA adaptation, and dense-mask upper-bound comparisons.

## Layout

- `mil/`: training, evaluation, model, encoder, metric, and reporting modules.
- `scripts/run_frozen.sh`: cached-feature frozen-backbone MIL grid.
- `scripts/run_online_frozen.sh`: frozen backbone through the same online runner used by LoRA.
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

Run the complete reproducible pipeline—environment sync, every regime, and analysis—with:

```bash
./run_exp.sh
```

The default experiment seed order is `42 24 12` for frozen, online-frozen,
upper-bound, and both LoRA ranks. Dataset membership is deliberately independent
of those seeds: train/validation/test use one stratified split generated with
`SPLIT_SEED=1234`, and validation/test loaders never shuffle. Override experiment
seeds with `SEEDS`, for example `SEEDS="42" ./run_exp.sh`.

To run one regime at a time, review `configs/default.env`, then use:

```bash
./scripts/run_frozen.sh
./scripts/run_upperbound.sh
./scripts/run_lora.sh
```

For a matched frozen-versus-LoRA runner comparison:

```bash
BACKBONES="tipsv2" MIL_HEADS="abmil" OBJECTIVES="none" ./scripts/run_online_frozen.sh
```

Every setting can be overridden as an environment variable without editing the runner. For example:

```bash
BACKBONES="tipsv2 dinov3" MIL_HEADS="abmil" LORA_SEEDS="12 22 32 42 52" ./scripts/run_lora.sh
```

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
