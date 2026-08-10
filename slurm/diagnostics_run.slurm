#!/bin/bash
# ==============================================================================
# Gradient-masking diagnostics (D2-D6) for one checkpoint.
#
# Runs defences/masking_diagnostics.py against models/checkpoints/
# <MODEL>[_<VARIANT>]_eurosat.pt on canonical subset 0 and writes
# results/<MODEL>[_<VARIANT>]/diagnostics/tables/masking_diagnostics.csv.
#
# Cost: D2-D4 are PGD-family sweeps over one 1000-image subset (minutes on an
# A100, tens of minutes on vgg16_bn). D5 is one unbounded C&W subset — the
# dominant cost, roughly one C&W subset's runtime for the model (~1 h on
# resnet18/mobilenet, ~1.2 h on vgg16_bn at max_iter=60). D6 is two PGD-40
# runs. The 6 h limit covers the slowest (vgg16_bn) comfortably.
#
# Submit once per (MODEL, VARIANT) — including VARIANT="" for the baselines,
# whose D2-D5 rows are the comparison column in the diagnostics table.
# ==============================================================================

#SBATCH --job-name=maskdiag
#SBATCH --partition=gpu                 # EL9 post-migration: gpu (a100/h100/h100nvl pooled) — confirm via sinfo
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=rabdullazade1@sheffield.ac.uk

set -euo pipefail

MODEL="resnet18"                        # EDIT: resnet18 / vgg16_bn / mobilenet_v2
VARIANT="at_pgd_eps4"                   # EDIT: at_pgd_eps4 / at_fgsm_eps4, or "" for the baseline (skips D6)

# Match the sweep's effective C&W settings (SLURM overrides, not config.yaml).
CW_MAX_ITER=60
CW_BINARY_SEARCH_STEPS=9

# ── Environment ───────────────────────────────────────────────────────────────
module load Anaconda3/2025.06-1
source activate adv-robustness          # EDIT: match the conda env name you created

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm/logs results

nvidia-smi --query-gpu=name --format=csv,noheader || true

python defences/masking_diagnostics.py \
    --model "$MODEL" \
    ${VARIANT:+--variant "$VARIANT"} \
    --cw_max_iter "$CW_MAX_ITER" \
    --cw_binary_search_steps "$CW_BINARY_SEARCH_STEPS"
