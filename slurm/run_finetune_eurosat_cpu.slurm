#!/bin/bash
# ==============================================================================
# Fine-tune an ImageNet-pretrained backbone on EuroSAT — CPU-only variant.
#
# finetune_eurosat.py is plain PyTorch (no CUDA-specific code), so it runs
# correctly on CPU with no code changes — this just skips the GPU partition
# queue by requesting CPU cores instead. Worth it for resnet18/mobilenet_v2
# (small nets); vgg16_bn is ~138M params and much deeper, so expect this to
# take considerably longer than the GPU script for that one — if the queue
# for --partition=gpu isn't the bottleneck, prefer run_finetune_eurosat.slurm
# for vgg16_bn instead.
#
# EDIT everything marked EDIT below to match your cluster (partition name,
# conda env name, and MODEL).
# ==============================================================================

#SBATCH --job-name=finetune-eurosat-cpu
#SBATCH --partition=cpu                 # EDIT: confirm via sinfo — a CPU-only partition, no --gres needed
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16              # EDIT: more cores = more PyTorch intra-op parallelism, up to diminishing returns
#SBATCH --mem=32G
#SBATCH --time=03:00:00                 # EDIT: padded for CPU — resnet18/mobilenet_v2 should finish well under this; raise a lot for vgg16_bn
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err

set -euo pipefail

MODEL="vgg16_bn"                        # EDIT: resnet18 / vgg16_bn / mobilenet_v2

# ── Environment ───────────────────────────────────────────────────────────────
module load Anaconda3/2025.06-1
source activate adv-robustness          # EDIT: match the conda env name you created

# PyTorch's CPU intra-op thread pool defaults to all visible cores, which on a
# shared node can over-subscribe past what Slurm actually allocated — pin it
# to the cpus-per-task above instead.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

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

python experiments/phase1_whitebox/finetune_eurosat.py --model "$MODEL" --device cpu
