#!/bin/bash
# ==============================================================================
# Phase 1 (C&W on EuroSAT) — multi-GPU via PySpark, single node.
#
# Sibling of fgsm_run.slurm / ifgsm_run.slurm / pgd_run.slurm /
# jsma_run.slurm: one attack per script, so each can be submitted and timed
# independently. This is also the multi-GPU script — C&W has by far the
# highest per-subset cost, so it is the attack where raising --gres and
# GPUS_PER_NODE above 1 actually pays for itself.
#
# Runs experiments/phase1_whitebox/run_eurosat_fgsm_spark.py, which splits the
# (attack, ε, subset) grid — n_repeats single-cell tasks for C&W, which has no
# eps sweep — across Spark local[N] mode (N = GPUS_PER_NODE) on this node.
# pip-installed pyspark ships no standalone-cluster scripts, so each Spark
# worker process claims a GPU by round-robin ticket the first time it runs a
# task (see PHASE1_GPU_COUNT / PHASE1_GPU_LOCK_DIR below), instead of the
# OS-level CUDA_VISIBLE_DEVICES pinning a real standalone cluster would use.
#
# To measure the multi-GPU speedup on C&W:
# submit this job once with GPUS_PER_NODE=1 / --gres=gpu:1 and again with
# GPUS_PER_NODE=N / --gres=gpu:N (N>1) — compare the "wall-clock" line each
# run logs at the end. It should drop roughly N-fold since C&W's per-subset
# cost (binary_search_steps * max_iter optimiser steps) dwarfs FGSM/I-FGSM's,
# making it the attack parallelism helps most. Also compare directly against
# a serial run_eurosat.py --attacks cw run for the same config.
#
# EDIT everything marked EDIT below to match your cluster (partition name,
# module names, account, and GPUS_PER_NODE / --gres, which must agree).
# ==============================================================================

#SBATCH --job-name=cw
#SBATCH --partition=gpu                 # EL9 post-migration: gpu (a100/h100/h100nvl pooled) — confirm via sinfo
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2               # must match GPUS_PER_NODE below
#SBATCH --cpus-per-task=16              # 8 cores per GPU x 2 GPUs
#SBATCH --mem=32G                       # EuroSAT + a small ResNet18 don't need much
#SBATCH --time=18:30:00                 # see the sizing note in the parameter block below —
                                        # C&W runtime is linear in CW_MAX_ITER x N_REPEATS, and
                                        # several iter200 cells need REPEAT_OFFSET sharding to fit
#SBATCH --output=slurm/logs/%x-%j.out
#SBATCH --error=slurm/logs/%x-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=rabdullazade1@sheffield.ac.uk

set -euo pipefail

# Must match --gres=gpu:N above. Also sets Spark's local[N] parallelism, so
# N C&W subsets run concurrently, one per GPU.
GPUS_PER_NODE=2

# One attack per script (see the sibling launchers for the others). Keep this
# a single name, not a comma-separated list: it also names the results
# directory the archive step at the bottom copies out of.
ATTACKS="cw"

# Overridable per submission without editing this file, as positional args:
#     sbatch <this script> <MODEL> [VARIANT] [N_REPEATS] [REPEAT_OFFSET] \
#                          [CW_MAX_ITER] [SUBSET_SIZE] [RESULTS_DIR]
#     sbatch <this script> resnet18 at_pgd_eps4        # defended, n=30
#     sbatch <this script> resnet18 at_pgd_eps4 10     # defended, n=10
#     sbatch <this script> resnet18 ""          10     # baseline,  n=10
#     sbatch <this script> resnet18 ""          20 10  # baseline, subsets 10-29
#     sbatch <this script> resnet18 at_pgd_eps4 10 0 200 1000 results_iter200
#                                                      # defended @iter200,
#                                                      # written clear of results/
#     sbatch <this script> mobilenet_v2 at_fgsm_eps4 2 0 240 200 results_ladder/iter240
#                                                      # cheap budget probe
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
# (phase-2 plan §4.6) — C&W's per-subset spread is tight enough that 10
# subsets already give a usable CI, and analyse_significance pairs a
# 10-repeat run against the baseline's 30 over the shared seed prefix.
VARIANT="${2:-${VARIANT:-}}"

# EDIT: protocol size for this run. Defaults below match the Colab smoke
# test (n_repeats=1, subset_size=1000, batch_size=128, cw_max_iter=10,
# cw_binary_search_steps=2) so the wall-clock this job logs is directly
# comparable to your Colab s/img numbers. Once you've confirmed the speedup,
# bump N_REPEATS=30 and the cw_* values back to the config.yaml defaults
# (9 / 100) for the real full-protocol run.
N_REPEATS="${3:-${N_REPEATS:-30}}"

# Positional 4 and 5 shard a cell that would otherwise blow the wall clock, and
# select the C&W optimisation budget. Both default to the previous hardcoded
# behaviour, so existing submissions are unaffected.
#
#   REPEAT_OFFSET  subsets [OFFSET, OFFSET+N_REPEATS) of the canonical
#                  sequence. Seeds are prefix-stable, so offset 0/10/20 with
#                  N_REPEATS=10 reproduce a single 30-repeat run exactly.
#                  Non-zero offsets write raw_repeatsNN-MM.csv, not raw.csv.
#   CW_MAX_ITER    C&W steps per binary-search step. Runtime is linear in it:
#                  iter200 costs 3.33x iter60. Measured per-subset seconds at
#                  iter60 (1000 images): resnet ~1.3k, mobilenet ~2.0k,
#                  vgg ~3.6k — multiply by CW_MAX_ITER/60 and by N_REPEATS to
#                  size a job against the --time above.
REPEAT_OFFSET="${4:-${REPEAT_OFFSET:-0}}"
CW_MAX_ITER="${5:-${CW_MAX_ITER:-60}}"

# Positional 6 and 7, NOT environment variables. Stanage defaults to
# SBATCH_EXPORT=NONE, so `RESULTS_DIR=x sbatch ...` silently does nothing —
# the job would run at full subset size and overwrite results/. Do not "fix"
# that with --export=ALL: that propagates the login shell's activated conda
# env, `source activate` below then resolves against base Anaconda, and the
# job dies on `import torch`.
#
#   SUBSET_SIZE  images per subset. Drop it for a cheap diagnostic probe;
#                leave at 1000 for anything reported.
#   RESULTS_DIR  output tree for THIS run. Set it whenever the run varies a
#                knob you intend to compare against the existing tables —
#                without it the run overwrites results/<cell>/cw/tables/raw.csv
#                and the comparison baseline is gone.
SUBSET_SIZE="${6:-${SUBSET_SIZE:-1000}}"
RESULTS_DIR="${7:-${RESULTS_DIR:-}}"

BATCH_SIZE="${BATCH_SIZE:-128}"
CW_BINARY_SEARCH_STEPS="${CW_BINARY_SEARCH_STEPS:-9}"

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
# torchvision's EuroSAT loader downloads + extracts on first use. With
# GPUS_PER_NODE worker processes potentially hitting this concurrently on a
# first run, that's a race. Pre-populate ./data once, e.g. from a login node:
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

SPARK_WORK_ROOT="/mnt/parscratch/users/acs25ra/spark-work/${SLURM_JOB_ID}"   # EDIT: your parscratch path — job-ID-scoped so concurrent cw/jsma submissions never share lock/scratch dirs
export SPARK_LOG_DIR="$SLURM_SUBMIT_DIR/slurm/logs"
export SPARK_CONF_DIR="$SPARK_WORK_ROOT/conf"
SPARK_LOCAL_DIR="$SPARK_WORK_ROOT/local"
mkdir -p "$SPARK_WORK_ROOT" "$SPARK_LOG_DIR" "$SPARK_CONF_DIR" "$SPARK_LOCAL_DIR"

# ── GPU pinning for Spark local mode ─────────────────────────────────────────
# pip-installed pyspark ships no standalone-cluster scripts (no
# start-master.sh), so we run in local[N] mode instead of a real cluster.
# Local mode gives every worker process the same CUDA_VISIBLE_DEVICES, so
# GPU pinning happens inside the Python driver instead (see _claim_gpu in
# run_eurosat_fgsm_spark.py) — each worker process takes a round-robin ticket
# from PHASE1_GPU_LOCK_DIR the first time it runs a task, and ticket N uses
# GPU N % GPUS_PER_NODE. Surplus workers share a GPU rather than failing.
# This directory must be per-job and start empty, or ticket numbering carries
# over from a previous run and skews the assignment.
export PHASE1_GPU_COUNT="$GPUS_PER_NODE"
export PHASE1_GPU_LOCK_DIR="$SPARK_WORK_ROOT/gpu-locks"
rm -rf "$PHASE1_GPU_LOCK_DIR"   # clear tickets from any previous run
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
echo "  subsets    : ${REPEAT_OFFSET}-$((REPEAT_OFFSET + N_REPEATS - 1)) of the canonical sequence"
echo "  cw budget  : max_iter=${CW_MAX_ITER}  binary_search_steps=${CW_BINARY_SEARCH_STEPS}"
echo "  results    : ${RESULTS_DIR:-results}/${MODEL}${VARIANT:+_$VARIANT}/${ATTACKS}/"
echo "======================================================================"

# ── Submit the driver: one Spark task per (attack, ε, subset) cell, up to
#    GPUS_PER_NODE running concurrently ─────────────────────────────────────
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
    --cw_max_iter "$CW_MAX_ITER" \
    --cw_binary_search_steps "$CW_BINARY_SEARCH_STEPS"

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
TAG="iter${CW_MAX_ITER}_bss${CW_BINARY_SEARCH_STEPS}_rep${N_REPEATS}_job${SLURM_JOB_ID}"
SHARD=""
if [[ "$REPEAT_OFFSET" -ne 0 ]]; then
    SHARD=$(printf '_repeats%02d-%02d' "$REPEAT_OFFSET" "$((REPEAT_OFFSET + N_REPEATS - 1))")
fi
cp "${TABLES_DIR}/raw${SHARD}.csv"     "${ARCHIVE_DIR}/raw_${TAG}.csv"
cp "${TABLES_DIR}/summary${SHARD}.csv" "${ARCHIVE_DIR}/summary_${TAG}.csv"
echo "Archived tables -> ${ARCHIVE_DIR}/{raw,summary}_${TAG}.csv"
