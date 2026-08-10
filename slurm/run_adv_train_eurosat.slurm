#!/bin/bash
# ==============================================================================
# Adversarially fine-tune a backbone on EuroSAT (RQ4).
#
# Produces models/checkpoints/<MODEL>_<VARIANT>_eurosat.pt (+ .classes.json)
# and results/tables/finetune_<MODEL>_<VARIANT>_eurosat.json, required before
# running any attack launcher with VARIANT set.
#
# Cost calibration: the standard 15-epoch fine-tune takes 1.3-3.8 min per
# model on an A100. AT-PGD is ~8x per epoch (7 inner PGD steps + the PGD-10
# robust-val pass) at 30 epochs, so worst case (vgg16_bn) is ~2 h; the 4 h
# limit is generous headroom. AT-FGSM is ~2x per epoch and much faster.
#
# EDIT everything marked EDIT below to match your cluster (partition name,
# conda env name, MODEL / VARIANT / SEED).
# ==============================================================================

#SBATCH --job-name=advtrain-eurosat
#SBATCH --partition=gpu                 # EL9 post-migration: gpu (a100/h100/h100nvl pooled) — confirm via sinfo
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=rabdullazade1@sheffield.ac.uk

set -euo pipefail

# Overridable from the submit line, e.g.
#   sbatch --export=ALL,MODEL=vgg16_bn,VARIANT=at_fgsm slurm/run_adv_train_eurosat.slurm
MODEL="${MODEL:-resnet18}"              # resnet18 / vgg16_bn / mobilenet_v2
VARIANT="${VARIANT:-at_pgd}"            # at_pgd / at_fgsm
SEED="${SEED:-}"                        # leave empty for the reference run (config seed 42);
                                        # set 43/44/45 for the ResNet-18 training-variance runs
                                        # (checkpoint slug then becomes ${VARIANT}_s${SEED})

# ── Environment ───────────────────────────────────────────────────────────────
module load Anaconda3/2025.06-1
source activate adv-robustness          # EDIT: match the conda env name you created

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm/logs models/checkpoints results/tables

# ── Make sure the EuroSAT dataset is already on disk ─────────────────────────
# Compute nodes have no internet access. Pre-populate ./data once from a login
# node and verify it (see run_finetune_eurosat.slurm for the exact commands).

nvidia-smi --query-gpu=name --format=csv,noheader || true

python defences/adversarial_training.py \
    --model "$MODEL" \
    --variant "$VARIANT" \
    ${SEED:+--seed "$SEED"}
