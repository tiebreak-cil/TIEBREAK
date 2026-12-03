# TIEBREAK: Inference-Time Arbitration for Expert Expansion Approaches in Class-Incremental Learning

This repository contains the official PyTorch implementation of
**TIEBREAK: Inference-Time Arbitration for Expert Expansion Approaches in Class-Incremental Learning**.

## Overview

TIEBREAK introduces a selective inference-time arbitration mechanism for
expert-per-task class-incremental learning, using an expert-independent
reference route and a data-driven threshold to improve task assignment.

## Getting Started

### Environment

The experiments use the following environment:

- `python==3.9.25`
- `torch==2.0.1+cu118`
- `torchvision==0.15.2+cu118`
- `timm==0.6.12`
- `numpy==1.25.2`
- `scikit-learn==1.6.1`
- `cudatoolkit==11.8`

### Datasets

Place all datasets in the shared `data/` directory at the repository root.

### Running Experiments

Each base method is provided in a separate subfolder:

- `CL-LoRA-TIEBREAK/`
- `DualPrompt-TIEBREAK/`
- `EASE-TIEBREAK/`
- `CODA-TIEBREAK/`
- `SD-LoRA-TIEBREAK/`
- `InfLoRA-TIEBREAK/`

Run an experiment from the corresponding method directory using:

```bash
python main.py --config ./exps/tiebreak_<method>_<dataset>.json
```

The following method identifiers are used in the configuration files:

| Base Method | Identifier |
|---|---|
| CL-LoRA | `cllora` |
| DualPrompt | `dualprompt` |
| EASE | `ease` |
| CODA-Prompt | `coda` |
| SD-LoRA | `sdlora` |
| InfLoRA | `inflora` |

The following dataset identifiers are used in the configuration files:

| Dataset | Identifier |
|---|---|
| CIFAR-100 | `cifar` |
| ImageNet-R | `inr` |
| ImageNet-A | `ina` |
| VTAB | `vtab` |

For example:

```bash
cd CL-LoRA-TIEBREAK
python main.py --config ./exps/tiebreak_cllora_cifar.json
```

### Pre-trained Initializations

The following identifiers are used for the supported ViT-B/16 pre-trained
initializations:

| Pre-trained Initialization | Identifier |
|---|---|
| SUP-1K | `sup1k` |
| SUP-21K | `sup21k` |
| DINO-1K | `dino1k` |
| iBOT-1K | `ibot1k` |
| iBOT-21K | `ibot21k` |

Download the required checkpoints using:

```bash
bash setup_checkpoints.sh
```

Select the initialization at run time with `TB_PRETRAINED`. For example:

```bash
TB_PRETRAINED=dino1k python main.py \
    --config ./exps/tiebreak_cllora_cifar.json
```

If `TB_PRETRAINED` is not specified, SUP-21K is used by default.
