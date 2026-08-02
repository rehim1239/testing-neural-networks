# Testing Neural Networks — Dissertation Experiments

**MSc Cyber Security & AI | University of Sheffield**  
**Supervisor:** Rob Hierons  
**Framework:** Adversarial attacks as a software testing methodology for evaluating neural network robustness.

---

## Overview

This repository contains all experimental code, SLURM scripts, results, and analysis notebooks for the dissertation. The core research question is: how robust are pre-trained image classifiers against a structured taxonomy of adversarial attacks across multiple domains?

**Models:** ResNet-18 · VGG-16 · MobileNet-V2 (pre-trained checkpoints, not self-trained)  
**Datasets:** CIFAR-10 (baseline control) · EuroSAT (primary domain)  
**ML Framework:** PyTorch + IBM Adversarial Robustness Toolbox (ART)  
**HPC:** University of Sheffield Stanage (A100/H100 via SLURM)

---

## Attack Taxonomy (2×2 Framework)

| Category | Attacks |
|---|---|
| White-box Evasion | FGSM, PGD, C&W |
| Black-box Evasion | Square Attack |
| Backdoor / Poisoning | BadNets, Blended, Trojaning, IOTM |

**Perturbation budget sweep:** ε ∈ {2, 4, 8, 16}/255 — reference point ε = 8/255.

---

## Repository Structure

```
Testing Neural Network Experiments/
│
├── README.md
├── requirements.txt
├── config/
│   └── config.yaml              # Central config: models, datasets, ε values, paths
│
├── data/                        # Downloaded datasets (not committed to git)
│   └── README.md
│
├── models/
│   └── checkpoints/             # Pre-trained .pth checkpoints (not committed to git)
│
├── attacks/
│   ├── white_box/
│   │   ├── fgsm.py              # Fast Gradient Sign Method
│   │   ├── pgd.py               # Projected Gradient Descent (Madry et al.)
│   │   └── cw.py                # Carlini & Wagner L2 attack
│   ├── black_box/
│   │   └── square_attack.py     # Square Attack (Andriushchenko et al.)
│   └── backdoor/
│       ├── badnets.py           # BadNets trigger-based poisoning
│       ├── blended.py           # Blended injection attack
│       ├── trojaning.py         # Neural Trojaning
│       └── iotm.py              # IOTM attack
│
├── defences/
│   ├── adversarial_training.py  # Adversarial training (vs. white-box)
│   ├── input_preprocessing.py   # Input preprocessing (vs. black-box)
│   └── strip_detection.py       # STRIP detection (vs. backdoor)
│
├── experiments/
│   ├── phase0_pilot/            # Laptop pilot — throughput baseline before Stanage
│   ├── phase1_whitebox/         # Full white-box evasion sweeps
│   ├── phase2_blackbox/         # Full black-box evasion sweeps
│   ├── phase3_backdoor/         # Backdoor / poisoning experiments
│   └── phase4_consolidation/    # Cross-attack comparison and defence evaluation
│
├── slurm/
│   ├── run_whitebox.sh          # SLURM job: white-box attacks
│   ├── run_blackbox.sh          # SLURM job: black-box attacks
│   └── run_backdoor.sh          # SLURM job: backdoor attacks
│
├── utils/
│   ├── datasets.py              # Dataset loading (CIFAR-10, EuroSAT)
│   ├── metrics.py               # Accuracy, ASR, perturbation metrics
│   └── visualization.py         # Result plots and adversarial example grids
│
├── notebooks/
│   └── analysis.ipynb           # Post-experiment analysis and figure generation
│
└── results/
    ├── figures/                 # Generated plots (accuracy vs. ε curves, etc.)
    └── tables/                  # CSV result tables per attack/model/dataset
```

---

## Experimental Phases

| Phase | Description | Hardware |
|---|---|---|
| 0 — Pilot | Single model + CIFAR-10 + FGSM. Validates pipeline, measures throughput. | Laptop (RTX 3060, 6 GB) |
| 1 — White-box | FGSM, PGD, C&W × {ResNet-18, VGG-16, MobileNet-V2} × {CIFAR-10, EuroSAT} × ε sweep | Stanage A100 |
| 2 — Black-box | Square Attack × same model/dataset/ε grid | Stanage A100 |
| 3 — Backdoor | BadNets, Blended, Trojaning, IOTM × models × datasets | Stanage A100 |
| 4 — Consolidation | Defence evaluation, cross-attack comparison, final tables | Stanage A100 |

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download datasets

```bash
# CIFAR-10 — auto-downloaded by torchvision
python -c "import torchvision; torchvision.datasets.CIFAR10('./data', download=True)"

# EuroSAT — auto-downloaded by torchvision into ./data/eurosat/2750/
# https://github.com/phelber/EuroSAT
python -c "from utils.datasets import get_eurosat_loaders; get_eurosat_loaders(data_dir='./data', download=True)"
```

> **Stanage note:** Pre-download datasets and checkpoints on the login node.  
> Compute nodes have no internet access.  
> Store datasets in `/mnt/parscratch/users/$USER/data/`.

### 3. Verify the setup — before running anything on a new machine

```bash
python experiments/phase1_whitebox/verify_environment.py --model resnet18
```

Run this once per machine (new cluster, fresh Colab runtime, new scratch filesystem). It exits
non-zero and lists the problem if this machine can't produce valid results.

It exists because of a failure that is otherwise completely silent. EuroSAT class indices come
from `ImageFolder`'s directory ordering, so a **partial** download or copy renumbers every class
after the gap. A model fine-tuned elsewhere then scores ~0% instead of ~95% — not ~10%, because
the labels are shifted rather than random — and since ASR is only defined over correctly-classified
clean images, every attack in the sweep reports `ASR = 0.0` while appearing to run perfectly.

That is exactly what happened here: a truncated copy on Stanage (18,193 of 27,000 images —
`AnnualCrop` and `Forest` absent, `HerbaceousVegetation` at 193/3000) shifted every label by −2 and
invalidated a full set of C&W and JSMA runs. `utils/datasets.py` and the runners now refuse to
start in that state, and each checkpoint carries a `*_eurosat.classes.json` manifest recording the
class ordering it was fine-tuned against.

### 4. Download model checkpoints

Pre-trained torchvision checkpoints are downloaded automatically on first use. For reproducibility, pin the torchvision version in `requirements.txt`.

EuroSAT has no published checkpoints — each is produced by `experiments/phase1_whitebox/finetune_eurosat.py`, which also writes the class manifest the checks above rely on. For a checkpoint that predates manifests, generate one on a machine whose dataset verifies clean:

```bash
python experiments/phase1_whitebox/verify_environment.py --model resnet18 --write-manifest
```

### 5. Configure

Edit `config/config.yaml` to set paths, ε values, batch sizes, and random seeds before running experiments.

---

## Running Experiments

### Local (Phase 0 pilot)

```bash
python experiments/phase0_pilot/run_pilot.py
```

### Stanage HPC (Phases 1–4)

```bash
# Submit white-box sweep
sbatch slurm/run_whitebox.sh

# Submit black-box sweep
sbatch slurm/run_blackbox.sh

# Submit backdoor sweep
sbatch slurm/run_backdoor.sh
```

Outputs (logs, checkpoints, result CSVs) are written to `/mnt/parscratch/users/$USER/results/`.

---

## Key References

| Paper | Role |
|---|---|
| Sun, Huang, Kroening et al. — *Testing DNNs* | Framing: adversarial attacks as software testing |
| Goodfellow et al. (2014) | FGSM |
| Madry et al. (2018) | PGD + adversarial training |
| Carlini & Wagner (2017) | C&W L2 attack |
| Andriushchenko et al. (2020) | Square Attack |
| Gu et al. (2017) | BadNets |
| Liu et al. (2018) | Trojaning Attack |
| Arshad et al. | IOTM |
| Gao et al. (2019) | STRIP detection |

---

## Notes

- All models use **pre-trained published checkpoints** (not self-trained) to avoid confounding attack measurements with training variance.
- CIFAR-10 is run **in-house** as a control baseline rather than relying on published numbers (which are confounded by differing training setups).
- EuroSAT is the **primary domain** — chosen because it is under-studied in adversarial robustness literature, making results a genuine contribution.
