#!/bin/bash
# ==============================================================================
# Background-chapter demonstration figure — imperceptible perturbation, flipped
# class (experiments/phase1_whitebox/make_demo_figure.py).
#
# CPU partition, no Spark, no GPU: this attacks ~32 64x64 tiles once, which is
# seconds of compute even on CPU. Requesting a GPU would mean queueing behind
# the real sweeps for a job that finishes before it would have started.
#
# This produces a figure, not results — no tables are written or archived, and
# nothing here feeds the phase-1 protocol numbers. Re-run it freely with
# different --eps / --pool_size until the figure looks right.
#
# EDIT everything marked EDIT below to match your cluster (partition name,
# conda env name) and MODEL to the backbone you want illustrated.
# ==============================================================================

#SBATCH --job-name=demo-figure
#SBATCH --partition=cpu                 # EDIT: confirm via sinfo — a CPU-only partition, no --gres needed
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00                 # padded heavily; the actual run is seconds
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

MODEL="resnet18"                        # EDIT: resnet18 / vgg16_bn / mobilenet_v2
VARIANT=""                              # EDIT: "" = baseline checkpoint; at_pgd / at_fgsm for a hardened one
ATTACK="pgd"
EPS=0.00784                             # 2/255 — smallest budget in the sweep, most convincingly imperceptible
POOL_SIZE=32                            # raise if too few images flip at this eps
N_EXAMPLES=2

# ── Environment ───────────────────────────────────────────────────────────────
module load Anaconda3/2025.06-1
source activate adv-robustness          # EDIT: match the conda env name you created

# PyTorch's CPU intra-op thread pool defaults to all visible cores, which on a
# shared node can over-subscribe past what Slurm actually allocated — pin it
# to the cpus-per-task above instead.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# matplotlib has no display on a compute node and will fail on the default
# interactive backend if DISPLAY happens to be set.
export MPLBACKEND=Agg

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm/logs results/figures

# ── Make sure the EuroSAT dataset is already on disk ─────────────────────────
# torchvision's EuroSAT loader downloads + extracts on first use, but compute
# nodes have no internet access. Pre-populate ./data once from a login node:
#     python -c "from utils.datasets import get_eurosat_loaders; get_eurosat_loaders(data_dir='./data', download=True)"
#
# Then verify it, once per machine: a partial download renumbers the ImageFolder
# class indices and a model fine-tuned elsewhere silently scores ~0%:
#     python experiments/phase1_whitebox/verify_environment.py
#
# The checkpoint at models/checkpoints/${MODEL}_eurosat.pt must also already
# exist (produced by finetune_eurosat.py) — this job does not train anything.

python experiments/phase1_whitebox/make_demo_figure.py \
    --config config/config.yaml \
    --model "$MODEL" \
    ${VARIANT:+--variant "$VARIANT"} \
    --attack "$ATTACK" \
    --eps "$EPS" \
    --pool_size "$POOL_SIZE" \
    --n_examples "$N_EXAMPLES"

echo "Figure written to results/figures/background_${ATTACK}_demo_eps*.{png,pdf} (+ .csv)"
