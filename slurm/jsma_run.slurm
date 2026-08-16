#!/bin/bash
# ==============================================================================
# Phase 1 (JSMA on EuroSAT) — single GPU via PySpark, single node.
#
# Sibling of cw_run.slurm, dedicated to a single-GPU JSMA run so it
# can be submitted alongside a C&W job without waiting for a scarce 2-GPU
# node — JSMA's runtime is data-dependent (see attacks/white_box/jsma.py)
# rather than a fixed iteration count, so it doesn't benefit from
# multi-GPU parallelism the way a 30-repeat C&W run does; one GPU running
# all 30 repeats serially, faster per-subset than Colab, is the right shape
# for this attack specifically.
#
# EDIT everything marked EDIT below to match your cluster (partition name,
# module names, conda env name).
# ==============================================================================

#SBATCH --job-name=jsma
#SBATCH --partition=gpu                 # EL9 post-migration: gpu (a100/h100/h100nvl pooled) — confirm via sinfo
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G                       # EuroSAT + a small ResNet18 don't need much
#SBATCH --time=18:00:00                 # was 10h, sized on baseline models. JSMA iterates until success rather
                                        # than for a fixed count, so it costs far more against a hardened model:
                                        # per 1000-image subset, baseline vgg16_bn averages ~600s but
                                        # vgg16_bn_at_fgsm_eps4 averages 2847s (sd 487), ~5x slower. A 20-subset
                                        # shard of that cell is 20 x 2847s = 15.8h expected, 17.0h at +2sd on the
                                        # sum -- the tightest job this limit has to hold. Size a new cell the same
                                        # way (20 x mean, not 20 x max: the sum averages the per-subset spread out).
                                        # C&W does not have this problem -- fixed iteration count, so defended
                                        # cells cost what baselines cost -- which is why cw_run.slurm still
                                        # sizes at 18:30 on 2 GPUs.
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=rabdullazade1@sheffield.ac.uk

set -euo pipefail

# Must match --gres=gpu:N above.
GPUS_PER_NODE=1

ATTACKS="jsma"

# Overridable per submission without editing this file, as positional args:
#     sbatch <this script> <MODEL> [VARIANT] [N_REPEATS] [REPEAT_OFFSET]
#     sbatch <this script> resnet18 at_pgd_eps4        # defended, n=30
#     sbatch <this script> resnet18 at_pgd_eps4 10     # defended, n=10
#     sbatch <this script> resnet18 ""          10     # baseline,  n=10
#     sbatch <this script> resnet18 ""          20 10  # baseline, subsets 10-29
#
# Args are used because Stanage disables environment propagation to jobs
# (SBATCH_EXPORT=NONE), so `MODEL=x sbatch ...` and `--export=ALL,MODEL=x`
# both silently fall through to the defaults below — the job runs, but
# against the wrong checkpoint. Positional args are passed by SLURM
# regardless of export policy.
#
# Resolution order: positional arg, then environment, then the default below.
# Bare `sbatch <this script>` therefore behaves exactly as it always has.
#
# EDIT: which fine-tuned backbone to attack — must already have a checkpoint
# at models/checkpoints/<MODEL>_eurosat.pt (produced by
# `python experiments/phase1_whitebox/finetune_eurosat.py --model <MODEL>`
# run once beforehand — this job does NOT fine-tune, it only attacks).
# Valid values: resnet18 | vgg16_bn | mobilenet_v2
MODEL="${1:-${MODEL:-mobilenet_v2}}"

# EDIT: defence variant to attack ("" = baseline fine-tuned checkpoint).
# Non-empty values (at_pgd_eps4 / at_fgsm_eps4 / at_pgd_eps4_s43 ...) load
# models/checkpoints/${MODEL}_${VARIANT}_eurosat.pt and write results under
# results/${MODEL}_${VARIANT}/ — checkpoint produced beforehand by
# `python defences/adversarial_training.py --model $MODEL --variant <v>`.
# For defended checkpoints, drop N_REPEATS to 10: a declared budget asymmetry
# (phase-2 plan §4.6) — analyse_significance pairs a 10-repeat run against
# the baseline's 30 over the shared seed prefix.
VARIANT="${2:-${VARIANT:-}}"

# Full-protocol values. theta/gamma already default to these in
# config.yaml (validated on Colab: 98.84% ASR at 0.560s/img on a real
# 1000-image subset) — passed explicitly here anyway so this script stays
# correct even if the config default ever changes.
N_REPEATS="${3:-${N_REPEATS:-30}}"

# Subsets [OFFSET, OFFSET+N_REPEATS) of the canonical sequence. Seeds are
# prefix-stable, so this extends an existing n=10 table to n=30 without
# recomputing 0-9. Non-zero offsets write raw_repeatsNN-MM.csv, not raw.csv.
REPEAT_OFFSET="${4:-${REPEAT_OFFSET:-0}}"

# Positional, NOT environment variables — Stanage defaults to
# SBATCH_EXPORT=NONE, so `RESULTS_DIR=x sbatch ...` silently does nothing.
# Don't work around that with --export=ALL; it breaks conda activation below.
SUBSET_SIZE="${5:-${SUBSET_SIZE:-1000}}"
RESULTS_DIR="${6:-${RESULTS_DIR:-}}"

BATCH_SIZE="${BATCH_SIZE:-128}"
JSMA_THETA="${JSMA_THETA:-0.1}"
JSMA_GAMMA="${JSMA_GAMMA:-0.1}"

# ── Environment ───────────────────────────────────────────────────────────────
# GPU nodes on Stanage don't have Java/17.0.4 in their module tree (only the
# default/CPU partition does). Rather than depend on a module that may not
# exist on whichever node type the job lands on, Java is installed straight
# into the conda env instead:
#     conda install -c conda-forge openjdk=17 -y
# (run that once from a login node, inside the activated env, before submitting)
module load Anaconda3/2025.06-1

source activate adv-robustness        # EDIT: match the conda env name you created
export JAVA_HOME="$(dirname "$(dirname "$(which java)")")"

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm/logs results/tables results/figures

# ── Make sure the EuroSAT dataset is already on disk ─────────────────────────
# torchvision's EuroSAT loader downloads + extracts on first use, but compute
# nodes have no internet access. Pre-populate ./data once, e.g. from a login
# node, before submitting this job:
#     python -c "from utils.datasets import get_eurosat_loaders; get_eurosat_loaders(data_dir='./data', download=True)"
#
# Then verify it, once per machine, before submitting anything: a partial
# download/copy renumbers the ImageFolder class indices and a model fine-tuned
# elsewhere silently scores ~0%, which shows up as ASR=0.0 across a whole sweep:
#     python experiments/phase1_whitebox/verify_environment.py

# ── Locate the pip-installed Spark distribution (no separate module needed) ─
export PYSPARK_PYTHON="$(command -v python)"
export PYSPARK_DRIVER_PYTHON="$(command -v python)"
export SPARK_HOME="$(python -c 'import pyspark, os; print(os.path.dirname(pyspark.__file__))')"
export PATH="$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"

SPARK_WORK_ROOT="/mnt/parscratch/users/acs25ra/spark-work/${SLURM_JOB_ID}"   # EDIT: your parscratch path — job-ID-scoped so this never collides with a concurrent C&W submission
export SPARK_LOG_DIR="$SLURM_SUBMIT_DIR/slurm/logs"
export SPARK_CONF_DIR="$SPARK_WORK_ROOT/conf"
SPARK_LOCAL_DIR="$SPARK_WORK_ROOT/local"
mkdir -p "$SPARK_WORK_ROOT" "$SPARK_LOG_DIR" "$SPARK_CONF_DIR" "$SPARK_LOCAL_DIR"

# ── GPU pinning for Spark local mode ─────────────────────────────────────────
# With GPUS_PER_NODE=1 there's only one GPU to use, so _claim_gpu in
# run_eurosat_fgsm_spark.py skips the lock-file coordination entirely and
# just always uses GPU 0 — no contention possible regardless of worker
# reuse behaviour. PHASE1_GPU_LOCK_DIR is still set/cleared for consistency
# with the multi-GPU script, but won't actually be touched at GPUS_PER_NODE=1.
export PHASE1_GPU_COUNT="$GPUS_PER_NODE"
export PHASE1_GPU_LOCK_DIR="$SPARK_WORK_ROOT/gpu-locks"
rm -rf "$PHASE1_GPU_LOCK_DIR"
mkdir -p "$PHASE1_GPU_LOCK_DIR"

# ── Record what this submission actually resolved to ─────────────────────────
# The identity variables are env-overridable, so the script text no longer
# proves what ran. Echo the resolved values into the job log: this is the only
# on-disk record tying a SLURM job ID to the checkpoint it attacked.
echo "=== ${SLURM_JOB_ID}  $(date -Is) ==="
echo "  host       : $(hostname)"
echo "  gpu        : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | paste -sd'; ' || echo 'n/a')"
echo "  attacks    : ${ATTACKS}"
echo "  model      : ${MODEL}"
echo "  variant    : ${VARIANT:-<baseline>}"
echo "  checkpoint : models/checkpoints/${MODEL}${VARIANT:+_$VARIANT}_eurosat.pt"
echo "  n_repeats  : ${N_REPEATS}   subset_size: ${SUBSET_SIZE}   batch_size: ${BATCH_SIZE}"
echo "  results    : results/${MODEL}${VARIANT:+_$VARIANT}/${ATTACKS}/"
echo "======================================================================"

# ── Submit the driver ─────────────────────────────────────────────────────────
spark-submit \
    --master "local[$GPUS_PER_NODE]" \
    --conf spark.python.worker.reuse=true \
    --conf spark.task.maxFailures=1 \
    --conf spark.driver.memory=16g \
    --conf spark.local.dir="$SPARK_LOCAL_DIR" \
    experiments/phase1_whitebox/run_eurosat_fgsm_spark.py \
    --config config/config.yaml \
    --attacks "$ATTACKS" \
    --model "$MODEL" \
    ${VARIANT:+--variant "$VARIANT"} \
    --n_repeats "$N_REPEATS" \
    --repeat_offset "$REPEAT_OFFSET" \
    ${RESULTS_DIR:+--results_dir "$RESULTS_DIR"} \
    --subset_size "$SUBSET_SIZE" \
    --batch_size "$BATCH_SIZE" \
    --jsma_theta "$JSMA_THETA" \
    --jsma_gamma "$JSMA_GAMMA"

# ── Archive this run's tables under a settings-tagged name ───────────────────
# run_eurosat_fgsm_spark.py overwrites results/<MODEL>/<attack>/tables/raw.csv
# and summary.csv on every run, so a sweep that varies one knob would leave
# only the last submission's numbers behind. Copy them somewhere the next
# submission can't clobber, tagged with the settings that produced them.
#
# This has to live on shared storage, not /tmp — inside a job /tmp is the
# compute node's local disk and is gone the moment the job ends.
#
# `set -euo pipefail` plus spark-submit above means this is only reached when
# the run actually succeeded, so a failed job never archives a stale table.
#
# A non-zero REPEAT_OFFSET writes raw_repeatsNN-MM.csv and leaves raw.csv
# untouched, so archiving raw.csv unconditionally would file the *previous*
# run's numbers under this job's tag. Mirror the driver's shard naming
# (run_eurosat_fgsm_spark.py, `_repeats{offset:02d}-{last:02d}`) instead.
TABLES_DIR="results/${MODEL}${VARIANT:+_$VARIANT}/${ATTACKS}/tables"
ARCHIVE_DIR="${TABLES_DIR}/runs"
mkdir -p "$ARCHIVE_DIR"
TAG="theta${JSMA_THETA}_gamma${JSMA_GAMMA}_rep${N_REPEATS}_job${SLURM_JOB_ID}"
SHARD=""
if [[ "$REPEAT_OFFSET" -ne 0 ]]; then
    SHARD=$(printf '_repeats%02d-%02d' "$REPEAT_OFFSET" "$((REPEAT_OFFSET + N_REPEATS - 1))")
fi
cp "${TABLES_DIR}/raw${SHARD}.csv"     "${ARCHIVE_DIR}/raw_${TAG}.csv"
cp "${TABLES_DIR}/summary${SHARD}.csv" "${ARCHIVE_DIR}/summary_${TAG}.csv"
echo "Archived tables -> ${ARCHIVE_DIR}/{raw,summary}_${TAG}.csv"
