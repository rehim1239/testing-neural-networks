"""
Phase 1 white-box — FGSM / I-FGSM / C&W / JSMA on EuroSAT, parallelized across GPUs with PySpark.

Same repeated sub-sampling protocol as run_eurosat.py (Experimental
Design §4.1): every (attack, ε, subset) cell — e.g. 2 attacks × 4 ε ×
n_repeats subsets for FGSM+I-FGSM, or n_repeats single-cell tasks for C&W
(no eps sweep, see below) — is an independent unit of work, so each cell
becomes one Spark task. This runs under Spark **local mode**
(`--master local[N]`, N = GPU count) via slurm/<attack>_run.slurm (one
launcher per attack: fgsm_run.slurm, ifgsm_run.slurm, pgd_run.slurm,
cw_run.slurm, jsma_run.slurm) —
pip-installed pyspark ships no standalone-cluster scripts (start-master.sh
etc.), so a real multi-node/multi-process standalone cluster isn't
available here.

C&W is far more expensive per task than FGSM/I-FGSM (binary_search_steps *
max_iter optimiser iterations per subset, vs. 1 or max_iter gradient
steps), so it's the attack where multi-GPU Spark parallelism pays off
most: with GPUS_PER_NODE=N, up to N subsets run concurrently instead of
serially, so wall-clock for a C&W-only run should drop roughly N-fold
versus the equivalent run_eurosat.py --attacks cw run (see wall_elapsed
logged at the end of main() — compare it directly against run_eurosat.py's
total elapsed time for the same n_repeats/subset_size/cw config to measure
the actual gain).

Since local mode has no per-process CUDA_VISIBLE_DEVICES pinning (all
Spark python worker processes are children of the same driver and see all
GPUs), each worker process instead claims a GPU for itself the first time
it handles a task (see `_claim_gpu`) and keeps using it for every
subsequent task routed to it — `spark.python.worker.reuse=true` keeps
worker processes alive across tasks, so this claim-once pattern gives
"one worker == one GPU" without OS-level process pinning.

`_claim_gpu` hands out round-robin ticket numbers rather than exclusive
per-GPU locks, so a worker count that exceeds the GPU count degrades to
sharing a GPU instead of failing the job. Worker lifetime in local mode
is Spark's business, not ours, and the previous exclusive-lock scheme
turned any surplus worker into a hard abort.

Each worker process lazily loads the model / ART classifier / 30 fixed
subsets once (see `_get_worker_state`) and reuses them across every task
routed to that process, so the 240 tasks pay full setup cost once per
worker, not once per task.

Outputs land in the same results/<model>/<attack>/{tables,figures}/ layout
run_eurosat.py uses (raw.csv, summary.csv, accuracy_vs_eps.png,
phase1_eurosat_examples_epsNN.png) — same file names, same columns, same
folder scheme, just computed in parallel.

Usage
-----
Not meant to be run directly with `python`; submit via spark-submit (see
any slurm/<attack>_run.slurm for the full launch sequence):

    spark-submit --master local[4] \\
        experiments/phase1_whitebox/run_eurosat_fgsm_spark.py \\
        --config config/config.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# ── repo root on sys.path ────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from pyspark import SparkConf, SparkContext

from utils.repeated_sampling import make_repeated_subsets
from utils.stats import summarise_metrics_by_group

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase1_eurosat_spark")

# See run_eurosat.py for what the "_success" columns restrict to and why.
METRIC_COLS = [
    "clean_acc", "adv_acc", "asr",
    "mean_linf", "max_linf", "mean_l2", "max_l2",
    "mean_linf_success", "max_linf_success", "mean_l2_success", "max_l2_success",
    "n_success",
    "throughput_img_s",
]

# Attacks this Spark driver knows how to build tasks/cells for.
SUPPORTED_ATTACKS = ("fgsm", "ifgsm", "pgd", "cw", "jsma")

# Maps a task's "display" attack name (used in row dicts / plot titles) back
# to the lowercase --attacks key, for building the results/<model>/<attack>/
# folder run_eurosat.py also writes to.
ATTACK_DISPLAY_TO_KEY = {"FGSM": "fgsm", "I-FGSM": "ifgsm", "PGD": "pgd", "C&W": "cw", "JSMA": "jsma"}

# Populated once per Spark executor process by `_get_worker_state`, and
# reused by every task PySpark subsequently routes to that same process.
# Module-level global by design — this is the standard PySpark idiom for
# amortising expensive per-worker setup (model load, GPU context, ...)
# across many small tasks.
_WORKER_STATE: dict = {}


# Worker processes that may ask for a GPU before we conclude something is
# wrong. Spark local mode should create a handful; a runaway loop creating
# thousands means a bug, not a scheduling quirk.
_MAX_GPU_TICKETS = 1024


def _claim_gpu(lock_dir: Path, num_gpus: int) -> int:
    """
    Assign this worker process a GPU, round-robin, by taking the lowest
    unclaimed ticket number. Spark local mode gives every worker process the
    same CUDA_VISIBLE_DEVICES (all GPUs visible to all processes), so pinning
    has to happen in-band like this rather than via env var.

    Ticket N maps to GPU `N % num_gpus`, so the first worker gets GPU 0, the
    second GPU 1, and so on. Tickets are taken with O_EXCL (atomic on every
    filesystem this runs on, including Lustre) and are never released.

    Not releasing them is the point. The previous scheme gave each GPU one
    lock file that a worker held for its lifetime, which assumed no more than
    `num_gpus` worker processes would ever exist. That assumption is not ours
    to make: `spark.python.worker.reuse=true` is a hint, not a guarantee, and
    a worker that dies mid-task, gets recycled, or simply lingers idle in the
    pool leaves its lock held. Once every lock was held the job died outright
    with "No free GPU lock" — at GPUS_PER_NODE=1 this was invisible, because
    the `num_gpus <= 1` shortcut below skips coordination entirely, so the
    whole failure mode only appeared on the first multi-GPU run (job 11097801).

    With tickets there is no such cliff. If more workers appear than there
    are GPUs they wrap around and share one, which for these models costs
    some speed and no correctness — strictly better than aborting a job that
    is hours into its C&W sweep.
    """
    if num_gpus <= 1:
        return 0

    lock_dir.mkdir(parents=True, exist_ok=True)
    for ticket in range(_MAX_GPU_TICKETS):
        try:
            fd = os.open(
                str(lock_dir / f"ticket-{ticket:04d}"),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
            )
        except FileExistsError:
            continue  # taken by another worker — try the next ticket
        os.write(fd, f"pid={os.getpid()}\n".encode())
        os.close(fd)

        gpu_id = ticket % num_gpus
        if ticket >= num_gpus:
            log.warning(
                f"[worker] ticket {ticket} exceeds {num_gpus} GPUs — sharing GPU "
                f"{gpu_id} with an earlier worker. Expect slower throughput; if this "
                f"repeats, check that spark.python.worker.reuse=true is set."
            )
        return gpu_id

    raise RuntimeError(
        f"Exhausted {_MAX_GPU_TICKETS} GPU tickets in {lock_dir} — worker processes "
        f"are being created without bound, which is a bug rather than contention."
    )


def _get_worker_state(
    cfg: dict, model_name: str, variant: str | None, seed: int, n_repeats: int, subset_size: int,
    repeat_offset: int = 0,
) -> dict:
    """
    Build (once per executor process) the fine-tuned model, ART classifier,
    and the 30 fixed repeated subsets, cached in `_WORKER_STATE`.

    Every worker independently reconstructs the same 30 subsets from the
    same master seed — cheap (index arithmetic over a small pool) and avoids
    shipping ~hundreds of MB of image arrays through Spark's serialisation.
    """
    if _WORKER_STATE:
        return _WORKER_STATE

    import matplotlib
    matplotlib.use("Agg")  # headless compute node — no display available

    import torch

    sys.path.insert(0, str(REPO_ROOT))
    from attacks.white_box.fgsm import build_art_classifier
    from models.model_loader import load_eurosat_model
    from utils.datasets import classes_from_loader, get_eurosat_loaders, loader_to_numpy
    from utils.sanity import assert_clean_accuracy, load_finetune_record

    if torch.cuda.is_available():
        num_gpus = int(os.environ.get("PHASE1_GPU_COUNT", "1"))
        lock_dir = Path(os.environ.get("PHASE1_GPU_LOCK_DIR", "/tmp/phase1_gpu_locks"))
        gpu_id = _claim_gpu(lock_dir, num_gpus)
        torch.cuda.set_device(gpu_id)
        device = f"cuda:{gpu_id}"
    else:
        device = "cpu"
    torch.manual_seed(seed)

    ds_cfg = cfg["datasets"]["eurosat"]
    ft_cfg = cfg["finetune"]["eurosat"]
    p1_cfg = cfg["phase1"]
    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_dir"]

    _, test_loader = get_eurosat_loaders(
        data_dir=str(data_dir),
        batch_size=p1_cfg["batch_size"],
        test_fraction=ft_cfg["test_fraction"],
        num_samples=p1_cfg.get("num_samples"),
        seed=seed,
    )
    x_pool, y_pool = loader_to_numpy(test_loader)
    # `offset` slices the canonical sequence rather than restarting it, so a
    # shard covering subsets 10-29 draws exactly the images a single 30-repeat
    # run would have drawn for those indices (derive_subset_seeds is
    # prefix-stable). Without this a shard would silently re-run subsets 0-19
    # under different labels.
    subsets = make_repeated_subsets(
        x_pool, y_pool, subset_size=subset_size, n_repeats=n_repeats, master_seed=seed,
        offset=repeat_offset,
    )

    model = load_eurosat_model(
        model_name, ckpt_dir, device,
        expected_classes=classes_from_loader(test_loader),
        variant=variant,
    )
    classifier = build_art_classifier(
        model=model,
        mean=tuple(ds_cfg["mean"]),
        std=tuple(ds_cfg["std"]),
        input_shape=(3, ds_cfg["image_size"], ds_cfg["image_size"]),
        num_classes=ds_cfg["num_classes"],
        device=device,
    )

    # Check clean accuracy here, during worker setup, rather than leaving it to
    # whichever cell runs first: an executor that fails now costs seconds, while
    # a C&W task that fails at the end costs its full 30+ minutes. The result is
    # cached into clean_preds, so this costs nothing — subset 0's cell would
    # have computed it anyway.
    clean_preds_0 = np.argmax(classifier.predict(subsets[0]["x"]), axis=1)
    ft_record = load_finetune_record(
        model_name, REPO_ROOT, cfg["paths"]["results_dir"], variant=variant,
    )
    assert_clean_accuracy(
        measured=float(np.mean(subsets[0]["y"] == clean_preds_0)),
        expected=ft_record.get("clean_accuracy") if ft_record else None,
        context=f"{model_name}{f' [{variant}]' if variant else ''} / EuroSAT, worker on {device}, "
                f"subset {repeat_offset}",
    )

    _WORKER_STATE.update({
        "device": device,
        "classifier": classifier,
        "subsets": subsets,
        "clean_preds": {0: clean_preds_0},  # subset_idx -> np.ndarray, rest filled lazily
        "batch_size": p1_cfg["batch_size"],
    })
    log.info(f"[worker] state initialised on device={device}")
    return _WORKER_STATE


def _run_one_cell(
    task: dict, cfg: dict, model_name: str, variant: str | None,
    seed: int, n_repeats: int, subset_size: int,
    repeat_offset: int = 0, results_dir: str | None = None,
) -> dict:
    """
    Run one (attack, ε, subset) cell. Executed on a Spark executor — must be
    self-contained (all imports local) since it's shipped to a separate
    process, possibly a separate node.
    """
    import matplotlib
    matplotlib.use("Agg")  # must precede the first `matplotlib.pyplot` import below

    from attacks.white_box.cw import CWL2Attack
    from attacks.white_box.fgsm import FGSMAttack
    from attacks.white_box.ifgsm import IFGSMAttack
    from attacks.white_box.jsma import JSMAAttack
    from attacks.white_box.pgd import PGDAttack
    from utils.metrics import summarise_attack
    from utils.visualization import EUROSAT_CLASSES, plot_adversarial_examples

    state = _get_worker_state(
        cfg, model_name, variant, seed, n_repeats, subset_size, repeat_offset,
    )
    classifier = state["classifier"]
    # task["subset_idx"] indexes this shard's slice of `subsets`; `subset_abs`
    # is its position in the canonical 30-subset sequence. Everything written
    # to disk uses the absolute index so shards are directly comparable and a
    # shard's checkpoint files can never collide with another's.
    subset_abs = repeat_offset + task["subset_idx"]
    subset = state["subsets"][task["subset_idx"]]
    x_sub, y_sub = subset["x"], subset["y"]

    if task["subset_idx"] not in state["clean_preds"]:
        state["clean_preds"][task["subset_idx"]] = np.argmax(classifier.predict(x_sub), axis=1)
    y_pred_clean = state["clean_preds"][task["subset_idx"]]

    if task["attack"] == "FGSM":
        attack = FGSMAttack(classifier, eps=task["eps"], batch_size=state["batch_size"])
    elif task["attack"] == "I-FGSM":
        attack = IFGSMAttack(
            classifier, eps=task["eps"], max_iter=task["max_iter"], batch_size=state["batch_size"],
        )
    elif task["attack"] == "PGD":
        attack = PGDAttack(
            classifier, eps=task["eps"], max_iter=task["max_iter"], eps_step=task.get("eps_step"),
            batch_size=state["batch_size"],
        )
    elif task["attack"] == "C&W":  # no eps budget, params come straight from config
        cw_cfg = cfg["attacks"]["cw"]
        attack = CWL2Attack(
            classifier,
            confidence=cw_cfg.get("confidence", 0.0),
            max_iter=cw_cfg["max_iter"],
            learning_rate=cw_cfg["learning_rate"],
            binary_search_steps=cw_cfg.get("binary_search_steps", 9),
            initial_const=cw_cfg.get("initial_const", 0.01),
            batch_size=state["batch_size"],
        )
    else:  # JSMA — no eps budget either, params come straight from config
        jsma_cfg = cfg["attacks"]["jsma"]
        attack = JSMAAttack(
            classifier,
            theta=jsma_cfg.get("theta", 0.1),
            gamma=jsma_cfg.get("gamma", 1.0),
            batch_size=state["batch_size"],
        )

    t0 = time.perf_counter()
    x_adv = attack.generate(x_sub, y_sub)
    elapsed = time.perf_counter() - t0
    y_pred_adv = attack.predict(classifier, x_adv)

    row = summarise_attack(
        eps=task["eps"],
        y_true=y_sub,
        y_pred_clean=y_pred_clean,
        y_pred_adv=y_pred_adv,
        x_clean=x_sub,
        x_adv=x_adv,
        elapsed_sec=elapsed,
    )
    row["attack"] = task["attack"]
    row["subset_idx"] = subset_abs
    row["subset_seed"] = subset["seed"]
    row["executor_device"] = state["device"]

    # Same results/<model>/<attack>/ layout run_eurosat.py writes to, so
    # Spark and non-Spark runs of the same attack land in one place. Defended
    # checkpoints get their own results/<model>_<variant>/ tree so a sweep
    # against them can never clobber the baseline tables.
    attack_key = ATTACK_DISPLAY_TO_KEY[task["attack"]]
    results_name = model_name if not variant else f"{model_name}_{variant}"
    attack_dir = (
        REPO_ROOT / (results_dir or cfg["paths"]["results_dir"]) / results_name / attack_key
    )
    tables_dir = attack_dir / "tables"
    figures_dir = attack_dir / "figures"

    # Checkpoint this task's row to its own file immediately — main()'s
    # .collect() doesn't return (and nothing else touches disk) until every
    # task in the job finishes, so without this a crash/preemption/wall-time
    # kill loses 100% of the job's compute, not just the unfinished part.
    # One file per task, not a shared/appended one, so concurrent GPU
    # workers never contend for the same file. If main() completes
    # normally these are superseded by the real raw.csv it writes.
    #
    # If it does NOT — wall-clock kill, preemption — recover with
    #     python experiments/phase4_consolidation/recover_checkpoints.py \
    #         --cell <cell> --attack <attack>
    # and not a bare concat of *.csv. This directory is never cleared, so it
    # accumulates files from every run that ever wrote to this cell; a plain
    # concat happily pools rows from different code versions and different
    # attack budgets into one table and reports no error. The recovery script
    # checks schema and configuration agreement first and refuses instead.
    ckpt_dir = tables_dir / "_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_name = (
        f"{task['attack'].replace('&', '').replace('-', '')}"
        f"_eps{round(task['eps']*255):02d}_subset{subset_abs:02d}.csv"
    )
    pd.DataFrame([row]).to_csv(ckpt_dir / ckpt_name, index=False)

    # Mirrors run_eurosat.py's per-subset line so a Spark run is as watchable as
    # a serial one. It has to be logged here, from the worker: main()'s
    # .collect() blocks until every task is done, so the driver has nothing to
    # print until the whole job finishes — on a 30-repeat C&W sweep that's most
    # of a day with no sign of progress. Logged after the checkpoint write, so
    # a line appearing means that subset's result is already on disk.
    # Subsets complete out of order when GPUS_PER_NODE > 1, hence "subset NN"
    # rather than a running "N/M" count.
    log.info(
        f"    [{task['attack']}] eps={round(task['eps']*255)}/255  "
        f"subset {subset_abs:02d} ({task['subset_idx'] + 1}/{n_repeats} in this shard) done: "
        f"adv_acc={row['adv_acc']*100:.2f}%  asr={row['asr']*100:.2f}%  "
        f"clean_acc={row['clean_acc']*100:.2f}%  "
        f"({elapsed:.1f}s, {elapsed / max(len(x_sub), 1):.3f}s/img, {state['device']})"
    )

    # One illustrative example grid per (attack, ε), from subset 0 only —
    # not all n_repeats, to avoid 240 near-duplicate figures.
    if subset_abs == 0:
        figures_dir.mkdir(parents=True, exist_ok=True)
        plot_adversarial_examples(
            x_clean=x_sub,
            x_adv=x_adv,
            y_true=y_sub,
            y_pred_adv=y_pred_adv,
            eps=task["eps"],
            class_names=EUROSAT_CLASSES,
            attack_name=task["attack"],
            save_path=figures_dir / f"phase1_eurosat_examples_eps{round(task['eps']*255):02d}.png",
        )

    return row


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_tasks(cfg: dict, n_repeats: int, attacks: list[str]) -> list[dict]:
    """One task per (attack, ε, subset) cell — the unit of Spark parallelism."""
    tasks: list[dict] = []
    if "fgsm" in attacks:
        for eps in cfg["attacks"]["fgsm"]["eps_values"]:
            for subset_idx in range(n_repeats):
                tasks.append({"attack": "FGSM", "eps": eps, "max_iter": None, "subset_idx": subset_idx})

    if "ifgsm" in attacks:
        ifgsm_cfg = cfg["attacks"]["ifgsm"]
        for eps in ifgsm_cfg["eps_values"]:
            for subset_idx in range(n_repeats):
                tasks.append({
                    "attack": "I-FGSM", "eps": eps, "max_iter": ifgsm_cfg["max_iter"], "subset_idx": subset_idx,
                })

    if "pgd" in attacks:
        pgd_cfg = cfg["attacks"]["pgd"]
        for eps in pgd_cfg["eps_values"]:
            for subset_idx in range(n_repeats):
                tasks.append({
                    "attack": "PGD", "eps": eps, "max_iter": pgd_cfg["max_iter"],
                    "eps_step": pgd_cfg.get("eps_step"), "subset_idx": subset_idx,
                })

    if "cw" in attacks:
        # C&W has no eps budget — one unbounded-L2 cell per subset, same
        # eps=0.0 placeholder convention run_eurosat.py uses for it.
        for subset_idx in range(n_repeats):
            tasks.append({"attack": "C&W", "eps": 0.0, "max_iter": None, "subset_idx": subset_idx})

    if "jsma" in attacks:
        # JSMA has no eps budget either (L0-style theta/gamma instead).
        for subset_idx in range(n_repeats):
            tasks.append({"attack": "JSMA", "eps": 0.0, "max_iter": None, "subset_idx": subset_idx})

    return tasks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 — FGSM / I-FGSM / PGD / C&W / JSMA on EuroSAT (PySpark, multi-GPU)")
    p.add_argument("--config",      type=str, default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument(
        "--attacks", type=str, default=None,
        help=f"Comma-separated attacks to run, from {list(SUPPORTED_ATTACKS)} "
             "(default: config phase1.attacks, filtered to what this script supports). "
             "Pass '--attacks cw' alone for a clean C&W-only timing comparison "
             "against run_eurosat.py's serial runtime.",
    )
    p.add_argument("--model",       type=str, default=None, help="Override config phase1.model")
    p.add_argument(
        "--variant", type=str, default=None,
        help="Defence-variant suffix selecting a hardened checkpoint (e.g. at_pgd, at_fgsm, "
             "at_pgd_s43). Loads models/checkpoints/<model>_<variant>_eurosat.pt and writes "
             "results under results/<model>_<variant>/ so baseline tables are never touched. "
             "Omit for the standard fine-tuned checkpoint.",
    )
    p.add_argument("--num_samples", type=int, default=None, help="Override config num_samples (None = full test split pool)")
    p.add_argument("--n_repeats",   type=int, default=None, help="Override config phase1.n_repeats (number of subsets per cell)")
    p.add_argument("--subset_size", type=int, default=None, help="Override config phase1.subset_size (images per subset)")
    p.add_argument("--batch_size",  type=int, default=None, help="Override config batch_size")
    p.add_argument(
        "--repeat_offset", type=int, default=0,
        help="Skip this many subsets from the start of the canonical sequence before drawing "
             "--n_repeats more (same master seed). Three runs with --n_repeats 10 at "
             "--repeat_offset 0/10/20 together draw exactly the same 30 subsets one "
             "--n_repeats 30 run would, split across shorter jobs — use this to keep a cell "
             "under the wall clock, or to extend an existing n=10 table to n=30 without "
             "recomputing 0-9. Non-zero offsets write raw_repeatsNN-MM.csv rather than "
             "raw.csv, so a shard can never overwrite another shard or a full run.",
    )
    p.add_argument(
        "--results_dir", type=str, default=None,
        help="Override config paths.results_dir for THIS run's output tree (e.g. results_iter200). "
             "Use it whenever a run varies a knob you want to compare against existing tables — "
             "without it the new run overwrites results/<cell>/<attack>/tables/raw.csv and the "
             "comparison baseline is gone. Finetune manifests are still read from the "
             "configured results_dir, so the clean-accuracy provenance check is unaffected.",
    )
    p.add_argument(
        "--cw_max_iter", type=int, default=None,
        help="Override config attacks.cw.max_iter (C&W optimisation steps per binary-search step)",
    )
    p.add_argument(
        "--cw_binary_search_steps", type=int, default=None,
        help="Override config attacks.cw.binary_search_steps "
             "(total per-batch iters = this * cw_max_iter — the main C&W cost knob)",
    )
    p.add_argument(
        "--jsma_theta", type=float, default=None,
        help="Override config attacks.jsma.theta (per-pixel perturbation size per step)",
    )
    p.add_argument(
        "--jsma_gamma", type=float, default=None,
        help="Override config attacks.jsma.gamma (max fraction of pixels JSMA may touch)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(Path(args.config))
    p1_cfg = cfg["phase1"]

    model_name  = args.model       if args.model       is not None else p1_cfg["model"]
    variant     = args.variant
    n_repeats   = args.n_repeats   if args.n_repeats   is not None else p1_cfg["n_repeats"]
    subset_size = args.subset_size if args.subset_size is not None else p1_cfg["subset_size"]
    if args.num_samples is not None:
        p1_cfg["num_samples"] = args.num_samples
    if args.batch_size is not None:
        p1_cfg["batch_size"] = args.batch_size
    if args.cw_max_iter is not None:
        cfg["attacks"]["cw"]["max_iter"] = args.cw_max_iter
    if args.cw_binary_search_steps is not None:
        cfg["attacks"]["cw"]["binary_search_steps"] = args.cw_binary_search_steps
    if args.jsma_theta is not None:
        cfg["attacks"]["jsma"]["theta"] = args.jsma_theta
    if args.jsma_gamma is not None:
        cfg["attacks"]["jsma"]["gamma"] = args.jsma_gamma

    attacks_to_run = (
        [a.strip().lower() for a in args.attacks.split(",")]
        if args.attacks is not None
        else [a for a in p1_cfg["attacks"] if a in SUPPORTED_ATTACKS]
    )
    unknown = [a for a in attacks_to_run if a not in SUPPORTED_ATTACKS]
    if unknown:
        raise ValueError(f"Unknown/unsupported attack(s) {unknown}; choose from {list(SUPPORTED_ATTACKS)}")
    attacks_slug = "_".join(attacks_to_run)

    seed = cfg["seed"]

    log.info("=" * 60)
    log.info(f"Phase 1 White-box (Spark) — {' + '.join(attacks_to_run)} × "
             f"{model_name}{f' [{variant}]' if variant else ''} × EuroSAT")
    log.info(f"  eval pool:     {p1_cfg.get('num_samples') or 'full held-out test split'}")
    log.info(f"  n_repeats:     {n_repeats}")
    log.info(f"  subset_size:   {subset_size}")
    log.info(f"  batch_size:    {p1_cfg['batch_size']}")
    log.info(f"  seed:          {seed}")
    if args.repeat_offset:
        log.info(f"  repeat_offset: {args.repeat_offset}  -> subsets "
                 f"{args.repeat_offset}-{args.repeat_offset + n_repeats - 1} of the canonical sequence")
    if args.results_dir:
        log.info(f"  results_dir:   {args.results_dir}  (overrides config paths.results_dir)")
    log.info("=" * 60)

    tasks = build_tasks(cfg, n_repeats, attacks_to_run)
    log.info(f"Built {len(tasks)} (attack, ε, subset) tasks")

    conf = SparkConf().setAppName(
        f"phase1-eurosat-{attacks_slug}-{model_name}{f'-{variant}' if variant else ''}"
    )
    sc = SparkContext(conf=conf)
    sc.setLogLevel("WARN")

    try:
        # One partition per task: with heterogeneous per-task runtime
        # (I-FGSM's 10 iterations vs. FGSM's 1), this lets Spark hand each
        # GPU worker the next task as soon as it's free, rather than
        # pinning a fixed static chunk of tasks to each worker up front.
        rdd = sc.parallelize(tasks, numSlices=len(tasks))
        t0 = time.perf_counter()
        rows = rdd.map(
            lambda t: _run_one_cell(
                t, cfg, model_name, variant, seed, n_repeats, subset_size,
                args.repeat_offset, args.results_dir,
            )
        ).collect()
        wall_elapsed = time.perf_counter() - t0
        log.info(f"All {len(rows)} tasks completed in {wall_elapsed:.1f}s wall-clock")
    finally:
        sc.stop()

    # ── save raw / summary / plots, one results/<model>/<attack>/ folder per
    #    attack — same layout run_eurosat.py writes to ─────────────────────
    raw_df = pd.DataFrame(rows)
    raw_df.insert(1, "model",   model_name)
    raw_df.insert(2, "variant", variant or "baseline")
    raw_df.insert(3, "dataset", "EuroSAT")
    raw_df = raw_df[["attack", "model", "variant", "dataset"] +
                     [c for c in raw_df.columns if c not in ("attack", "model", "variant", "dataset")]]

    import matplotlib
    matplotlib.use("Agg")
    from utils.visualization import plot_accuracy_vs_eps

    results_root = REPO_ROOT / (args.results_dir or cfg["paths"]["results_dir"])
    results_name = model_name if not variant else f"{model_name}_{variant}"

    # A non-zero offset means this invocation covers only a slice of the
    # protocol, so its outputs are tagged with the range they cover and never
    # land on raw.csv/summary.csv. Merge shards with
    # experiments/phase4_consolidation/merge_shards.py, which re-derives the
    # summary over the combined frame — concatenating summary files instead
    # would average the shard means and give the wrong CI.
    shard_tag = (
        f"_repeats{args.repeat_offset:02d}-{args.repeat_offset + n_repeats - 1:02d}"
        if args.repeat_offset else ""
    )
    if shard_tag:
        log.info(
            f"PARTIAL SHARD: {n_repeats} repeats at offset {args.repeat_offset} — outputs "
            f"tagged '{shard_tag}'. Merge every shard before quoting a CI."
        )
    summary_frames: list[pd.DataFrame] = []
    for attack_display, attack_raw_df in raw_df.groupby("attack", sort=False):
        attack_key = ATTACK_DISPLAY_TO_KEY[attack_display]
        tables_dir  = results_root / results_name / attack_key / "tables"
        figures_dir = results_root / results_name / attack_key / "figures"
        tables_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        raw_csv_path = tables_dir / f"raw{shard_tag}.csv"
        attack_raw_df.to_csv(raw_csv_path, index=False)
        log.info(f"Raw per-subset results ({len(attack_raw_df)} rows) saved -> {raw_csv_path}")

        # ── aggregate the repeats per ε into mean / std / 95% CI ────────────
        attack_summary_df = summarise_metrics_by_group(
            attack_raw_df, group_cols=["attack", "eps", "eps_over_255"], metric_cols=METRIC_COLS,
        )
        attack_summary_df.insert(1, "model",   model_name)
        attack_summary_df.insert(2, "variant", variant or "baseline")
        attack_summary_df.insert(3, "dataset", "EuroSAT")

        summary_csv_path = tables_dir / f"summary{shard_tag}.csv"
        attack_summary_df.to_csv(summary_csv_path, index=False)
        log.info(f"Aggregated summary (mean ± 95% CI over {n_repeats} repeats) saved -> {summary_csv_path}")

        plot_accuracy_vs_eps(
            df=attack_summary_df.sort_values("eps").reset_index(drop=True),
            title=f"Phase 1 — {attack_display}: {results_name} on EuroSAT (mean ± 95% CI, n={n_repeats})",
            save_path=figures_dir / f"accuracy_vs_eps{shard_tag}.png",
        )
        summary_frames.append(attack_summary_df)

    summary_df = pd.concat(summary_frames, ignore_index=True)

    # ── summary table ────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info(f"SUMMARY (mean ± 95% CI over {n_repeats} repeats)")
    log.info("=" * 60)
    display_df = summary_df[[
        "attack", "eps_over_255",
        "clean_acc_mean", "adv_acc_mean", "asr_mean", "throughput_img_s_mean",
    ]].rename(columns={
        "eps_over_255":          "eps (/255)",
        "clean_acc_mean":        "Clean Acc",
        "adv_acc_mean":          "Adv Acc",
        "asr_mean":              "ASR",
        "throughput_img_s_mean": "img/s",
    })
    print(display_df.to_string(index=False, float_format="{:.4f}".format))
    log.info("=" * 60)
    log.info(f"Phase 1 EuroSAT ({' + '.join(attacks_to_run)}, Spark) complete.")


if __name__ == "__main__":
    main()
