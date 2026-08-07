#!/bin/bash
# ==============================================================================
# Fine-tune an ImageNet-pretrained backbone on EuroSAT.
#
# Produces models/checkpoints/<model>_eurosat.pt, required before running
# experiments/phase1_whitebox/run_eurosat.py (or the spark variant).
#
# EDIT everything marked EDIT below to match your cluster (partition name,
# conda env name, and MODEL if you want a backbone other than resnet18).
# ==============================================================================

#SBATCH --job-name=finetune-eurosat
#SBATCH --partition=gpu                 # EL9 post-migration: gpu (a100/h100/h100nvl pooled) — confirm via sinfo
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00                 # 15 epochs on ResNet18/EuroSAT is quick; raise if it isn't enough
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

MODEL="mobilenet_v2"                        # EDIT: resnet18 / vgg16_bn / mobilenet_v2

# ── Environment ───────────────────────────────────────────────────────────────
module load Anaconda3/2025.06-1
source activate adv-robustness          # EDIT: match the conda env name you created

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm/logs models/checkpoints results/tables

# ── Make sure the EuroSAT dataset is already on disk ─────────────────────────
# torchvision's EuroSAT loader downloads + extracts on first use, but compute
# nodes have no internet access. Pre-populate ./data once from a login node:
#     python -c "from utils.datasets import get_eurosat_loaders; get_eurosat_loaders(data_dir='./data', download=True)"
#
# Then verify it, once per machine, before submitting anything: a partial
# download/copy renumbers the ImageFolder class indices and a model fine-tuned
# elsewhere silently scores ~0%, which shows up as ASR=0.0 across a whole sweep:
#     python experiments/phase1_whitebox/verify_environment.py
# before submitting this job.

python experiments/phase1_whitebox/finetune_eurosat.py --model "$MODEL"
