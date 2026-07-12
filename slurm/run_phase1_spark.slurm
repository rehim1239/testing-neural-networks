#!/bin/bash
# ==============================================================================
# Phase 1 (FGSM / I-FGSM on EuroSAT) — multi-GPU via PySpark, single node.
#
# Runs experiments/phase1_whitebox/run_eurosat_fgsm_spark.py, which splits the
# (attack, ε, subset) grid — 240 independent cells at the default 2 attacks ×
# 4 ε × 30 repeats — across one Spark worker per GPU on this node. Each worker
# is pinned to exactly one GPU via CUDA_VISIBLE_DEVICES, so there's no need
# for Spark's GPU-resource-discovery machinery: one worker == one GPU, always.
#
# EDIT everything marked EDIT below to match your cluster (partition name,
# module names, account, and GPUS_PER_NODE / --gres, which must agree).
# ==============================================================================

#SBATCH --job-name=phase1-fgsm-ifgsm-spark
#SBATCH --partition=gpu                 # confirmed via sinfo: gpu / gpu-h100 / gpu-h100-nvl
#SBATCH --nodes=1
#SBATCH --gres=gpu:1                    # must match GPUS_PER_NODE below
#SBATCH --cpus-per-task=16              # 8 cores per GPU
#SBATCH --mem=64G                       # EuroSAT + a small ResNet18 don't need much
#SBATCH --time=01:00:00                 # start conservative, raise once you know real runtime
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err


set -euo pipefail

# Must match --gres=gpu:N above.
GPUS_PER_NODE=1

# ── Environment ───────────────────────────────────────────────────────────────
# GPU nodes on Stanage don't have Java/17.0.4 in their module tree (only the
# default/CPU partition does). Rather than depend on a module that may not
# exist on whichever node type the job lands on, Java is installed straight
# into the conda env instead:
#     conda install -c conda-forge openjdk=17 -y
# (run that once from a login node, inside the activated env, before submitting)
module load Anaconda3/2024.02-1

source activate adv-robustness        # EDIT: match the conda env name you created
export JAVA_HOME="$(dirname "$(dirname "$(which java)")")"

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm/logs results/tables results/figures

# ── Make sure the EuroSAT dataset is already on disk ─────────────────────────
# torchvision's EuroSAT loader downloads + extracts on first use. With
# GPUS_PER_NODE worker processes potentially hitting this concurrently on a
# first run, that's a race. Pre-populate ./data once, e.g. from a login node:
#     python -c "from utils.datasets import get_eurosat_loaders; get_eurosat_loaders(data_dir='./data')"
# before submitting this job.

# ── Locate the pip-installed Spark distribution (no separate module needed) ─
export PYSPARK_PYTHON="$(command -v python)"
export PYSPARK_DRIVER_PYTHON="$(command -v python)"
export SPARK_HOME="$(python -c 'import pyspark, os; print(os.path.dirname(pyspark.__file__))')"
export PATH="$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

SPARK_WORK_ROOT="/mnt/parscratch/users/acs25ra"   # EDIT: your parscratch path
export SPARK_LOG_DIR="$SLURM_SUBMIT_DIR/slurm/logs"
export SPARK_CONF_DIR="$SPARK_WORK_ROOT/conf"
SPARK_LOCAL_DIR="$SPARK_WORK_ROOT/local"
mkdir -p "$SPARK_WORK_ROOT" "$SPARK_LOG_DIR" "$SPARK_CONF_DIR" "$SPARK_LOCAL_DIR"

HOST=$(hostname)
MASTER_URL="spark://${HOST}:7077"

# ── Start a standalone Spark master on this node ─────────────────────────────
export SPARK_MASTER_HOST="$HOST"
start-master.sh
sleep 5

# ── Start one Spark worker per GPU, each pinned to exactly one GPU ──────────
WORKER_PIDS=()
for ((gpu = 0; gpu < GPUS_PER_NODE; gpu++)); do
    CUDA_VISIBLE_DEVICES=$gpu "$SPARK_HOME/bin/spark-class" org.apache.spark.deploy.worker.Worker \
        "$MASTER_URL" \
        --host "$HOST" \
        --port $((7100 + gpu)) \
        --webui-port $((8081 + gpu)) \
        --cores 1 \
        --memory 16G \
        --work-dir "$SPARK_WORK_ROOT/work-$gpu" \
        >> "$SPARK_LOG_DIR/worker-${gpu}-${SLURM_JOB_ID}.log" 2>&1 &
    WORKER_PIDS+=($!)
done
sleep 10

cleanup() {
    echo "Stopping Spark workers and master..."
    for pid in "${WORKER_PIDS[@]:-}"; do kill "$pid" 2>/dev/null || true; done
    stop-master.sh || true
}
trap cleanup EXIT

# ── Submit the driver: one Spark task per (attack, ε, subset) cell, one
#    executor core per GPU worker started above ─────────────────────────────
spark-submit \
    --master "$MASTER_URL" \
    --total-executor-cores "$GPUS_PER_NODE" \
    --executor-cores 1 \
    --conf spark.task.cpus=1 \
    --conf spark.python.worker.reuse=true \
    --conf spark.driver.memory=8g \
    --conf spark.executor.memory=16g \
    --conf spark.local.dir="$SPARK_LOCAL_DIR" \
    experiments/phase1_whitebox/run_eurosat_fgsm_spark.py \
    --config config/config.yaml
