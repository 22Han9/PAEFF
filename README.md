# PAEFF: Progressive Adaptive EEG-fNIRS Fusion Framework

Official PyTorch model implementation for the manuscript:

> **PAEFF: A Progressive Adaptive EEG-fNIRS Fusion Framework for Cross-Subject Emotion Recognition and Covert Awareness Detection in Disorders of Consciousness**

## Repository Contents

This repository provides the core PyTorch architecture of **PAEFF**, organized into modular components:

```text
PAEFF/
├── paeff/
│   ├── __init__.py       # Package exports
│   ├── tokenizers.py     # Modality-specific spectral EEG and hemodynamic fNIRS tokenizers
│   ├── btsft.py          # Branch-Aware Temporal-Spatial Fusion Transformer (BTSFT) blocks
│   ├── adaptation.py     # AMA-Mixup and Progressive Branch-wise Domain-Adversarial Alignment (PBDA)
│   └── model.py          # Unified PAEFF network (BTSFT + optional PBDA heads)
├── examples/
│   └── verify_model.py   # Minimal synthetic forward/backward verification script
└── requirements.txt
```

### Scope of Release
- **Included**: Complete PAEFF model architecture (`BTSFT` backbone, `AMA-Mixup` module, `PBDA` branch-wise discriminators, progressive schedule, and a minimal synthetic forward/backward verification script).
- **Not Included**: Raw/processed datasets, preprocessing pipelines, dataset-specific evaluation/ablation scripts, and pretrained model checkpoints.

## Quick Start

Install dependencies (`Python >= 3.9`, `PyTorch >= 2.0`):

```bash
pip install -r requirements.txt
```

Run the synthetic verification script (verifies both 2-EEG/24-fNIRS and 32-EEG/72-fNIRS input configurations):

```bash
python -m examples.verify_model
```

### Basic Model Usage

```python
import torch
from paeff import PAEFF

model = PAEFF(
    eeg_channels=32,
    fnirs_channels=72,
    eeg_time=2500,
    fnirs_time=50,
    num_classes=2,
    num_subjects=9,   # Set to None for inference-only deployment
)

eeg = torch.randn(4, 32, 2500)
fnirs = torch.randn(4, 72, 50)
logits = model(eeg, fnirs)
```

## Data Availability

- The public **ZBra** multimodal emotion dataset is available from its original publication (*Wearable Music2Emotion*, ACM MM 2025).
- The self-collected clinical disorders of consciousness (DoC) EEG-fNIRS dataset is subject to institutional ethics and patient privacy restrictions and is available from the corresponding author upon reasonable request.
