"""
Phase 1 white-box — FGSM, I-FGSM (BIM), PGD, C&W (L2) and JSMA on EuroSAT.

Main entry point for Phase 1 white-box attacks; pass --attacks to choose
which one(s) to run.

Requires a fine-tuned checkpoint produced by finetune_eurosat.py
(models/checkpoints/<model>_eurosat.pt).

Implements the repeated sub-sampling protocol of Experimental Design §4.1:
for each (attack, ε) cell, the attack is measured on `n_repeats` (default
30) independent `subset_size`-image subsets of the EuroSAT test partition,
drawn with seeds derived from the master seed and reused across every cell.
Each headline metric is then reported as a mean with a 95% confidence
interval computed from those repeats (utils/stats.py). C&W and JSMA have no
eps budget, so each runs as a single cell rather than an ε sweep — see the
eps_values fallback in main().

Usage
-----
    python experiments/phase1_whitebox/run_eurosat.py
    python experiments/phase1_whitebox/run_eurosat.py --attacks pgd
    python experiments/phase1_whitebox/run_eurosat.py --attacks fgsm,ifgsm,pgd --num_samples 2000 --batch_size 64
    python experiments/phase1_whitebox/run_eurosat.py --attacks cw
    python experiments/phase1_whitebox/run_eurosat.py --attacks jsma
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

# ── repo root on sys.path ────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from attacks.white_box.cw import CWL2Attack
from attacks.white_box.fgsm import FGSMAttack, build_art_classifier
from attacks.white_box.ifgsm import IFGSMAttack
from attacks.white_box.jsma import JSMAAttack
from attacks.white_box.pgd import PGDAttack
from models.model_loader import load_eurosat_model
from utils.datasets import classes_from_loader, get_eurosat_loaders, loader_to_numpy
from utils.metrics import summarise_attack
from utils.repeated_sampling import make_repeated_subsets
from utils.sanity import assert_clean_accuracy, load_finetune_record
from utils.stats import summarise_metrics_by_group
from utils.visualization import EUROSAT_CLASSES, plot_accuracy_vs_eps, plot_adversarial_examples

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase1_eurosat")

# Metrics aggregated over the 30 repeats into mean / std / 95% CI.
# The "_success" perturbation columns are restricted to successfully-attacked,
# originally-correct images (utils.metrics.success_mask) — those are the ones to
# quote for the minimum-norm attacks, C&W and JSMA. The unrestricted columns are
# kept because that is what the Phase 1 tables were built on.
METRIC_COLS = [
    "clean_acc", "adv_acc", "asr",
    "mean_linf", "max_linf", "mean_l2", "max_l2",
    "mean_linf_success", "max_linf_success", "mean_l2_success", "max_l2_success",
    "n_success",
    "throughput_img_s",
]

# Every attack this runner knows how to sweep, keyed by the --attacks / config
# phase1.attacks name. "cfg_key" points at the matching attacks.<key> block in
# config.yaml (eps_values + any attack-specific hyperparameters); "kwargs_fn"
# picks the extra constructor kwargs (beyond classifier/eps/batch_size) out of
# that block.
ATTACK_REGISTRY: dict[str, dict] = {
    "fgsm": {
        "display":   "FGSM",
        "cfg_key":   "fgsm",
        "cls":       FGSMAttack,
        "kwargs_fn": lambda attack_cfg: {},
    },
    "ifgsm": {
        "display":   "I-FGSM",
        "cfg_key":   "ifgsm",
        "cls":       IFGSMAttack,
        "kwargs_fn": lambda attack_cfg: {"max_iter": attack_cfg["max_iter"]},
    },
    "pgd": {
        "display":   "PGD",
        "cfg_key":   "pgd",
        "cls":       PGDAttack,
        "kwargs_fn": lambda attack_cfg: {
            "max_iter": attack_cfg["max_iter"],
            "eps_step": attack_cfg.get("eps_step"),
        },
    },
    "cw": {
        "display":   "C&W (L2)",
        "cfg_key":   "cw",
        "cls":       CWL2Attack,
        # C&W has no eps budget (it minimises perturbation directly), so its
        # config block carries no eps_values — see the eps_values fallback in
        # main() below, which runs it as a single unbounded-L2 cell instead
        # of an eps sweep.
        "kwargs_fn": lambda attack_cfg: {
            "confidence":   attack_cfg.get("confidence", 0.0),
            "max_iter":     attack_cfg["max_iter"],
            "learning_rate": attack_cfg["learning_rate"],
            # Dominant cost driver: each binary-search step reruns max_iter
            # optimisation steps, so total per-batch iters = binary_search_steps
            # * max_iter. Override in config.yaml to trade accuracy for speed.
            "binary_search_steps": attack_cfg.get("binary_search_steps", 9),
            "initial_const":       attack_cfg.get("initial_const", 0.01),
        },
    },
    "jsma": {
        "display":   "JSMA",
        "cfg_key":   "jsma",
        "cls":       JSMAAttack,
        # JSMA has no eps budget either (L0-style pixel budget via theta/
        # gamma instead), so like C&W its config block carries no
        # eps_values — same fallback in main() applies.
        "kwargs_fn": lambda attack_cfg: {
            "theta": attack_cfg.get("theta", 0.1),
            "gamma": attack_cfg.get("gamma", 1.0),
        },
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(cfg_device: str) -> str:
    if cfg_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return cfg_device


def run_sweep(
    attack_name: str,
    attack_cls,
    attack_kwargs_fn,
    eps_values: list[float],
    classifier,
    subsets: list[dict],
    clean_preds: list[np.ndarray],
    batch_size: int,
    fig_dir: Path,
    prefix: str,
    raw_csv_path: Path,
) -> list[dict]:
    """
    Sweep one attack across ε values. For each ε, run the attack on every
    subset in `subsets` (design §4.1) and return one raw metrics row per
    (ε, subset) — i.e. `len(eps_values) * len(subsets)` rows.

    A single illustrative example grid is saved per ε, from the first subset.

    Each row is also appended to `raw_csv_path` immediately after it's
    computed (not just returned/written at the end), so a crash, kill, or
    disconnect partway through a long sweep — e.g. Colab's idle timeout on a
    multi-hour JSMA/C&W run — only costs the unfinished repeats, not
    everything computed so far. main() still does a final clean overwrite of
    the same path once the whole sweep finishes normally.
    """
    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    raw_csv_path.unlink(missing_ok=True)  # start this sweep with a clean file

    rows: list[dict] = []
    for eps in eps_values:
        eps_label = f"{round(eps*255)}/255"
        log.info(f"  [{attack_name}] ε = {eps_label}  ({len(subsets)} repeats) …")

        attack = attack_cls(classifier, eps=eps, batch_size=batch_size, **attack_kwargs_fn())

        eps_elapsed = 0.0
        for subset_idx, subset in enumerate(subsets):
            x_sub, y_sub = subset["x"], subset["y"]
            y_pred_clean_sub = clean_preds[subset_idx]

            t_start = time.perf_counter()
            x_adv = attack.generate(x_sub, y_sub)
            elapsed = time.perf_counter() - t_start
            eps_elapsed += elapsed

            y_pred_adv = attack.predict(classifier, x_adv)

            row = summarise_attack(
                eps=eps,
                y_true=y_sub,
                y_pred_clean=y_pred_clean_sub,
                y_pred_adv=y_pred_adv,
                x_clean=x_sub,
                x_adv=x_adv,
                elapsed_sec=elapsed,
            )
            row["attack"] = attack_name
            row["subset_idx"] = subset_idx
            row["subset_seed"] = subset["seed"]
            rows.append(row)

            pd.DataFrame([row]).to_csv(
                raw_csv_path, mode="a", header=not raw_csv_path.exists(), index=False,
            )

            log.info(
                f"    subset {subset_idx + 1}/{len(subsets)}: "
                f"adv_acc={row['adv_acc']*100:.2f}%  asr={row['asr']*100:.2f}%  "
                f"({elapsed:.1f}s, {elapsed / max(len(x_sub), 1):.3f}s/img)"
            )

            if subset_idx == 0:
                plot_adversarial_examples(
                    x_clean=x_sub,
                    x_adv=x_adv,
                    y_true=y_sub,
                    y_pred_adv=y_pred_adv,
                    eps=eps,
                    class_names=EUROSAT_CLASSES,
                    attack_name=attack_name,
                    save_path=fig_dir / f"{prefix}_examples_eps{round(eps*255):02d}.png",
                )

        adv_accs = [r["adv_acc"] for r in rows if r["eps"] == eps]
        asrs = [r["asr"] for r in rows if r["eps"] == eps]
        log.info(
            f"    adv_acc={np.mean(adv_accs)*100:.2f}% ± {np.std(adv_accs)*100:.2f}%  "
            f"ASR={np.mean(asrs)*100:.2f}% ± {np.std(asrs)*100:.2f}%  "
            f"({eps_elapsed:.1f}s total, {len(subsets)} repeats)"
        )
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 1 white-box — FGSM / I-FGSM / PGD / C&W / JSMA on EuroSAT")
    p.add_argument("--config",      type=str, default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument(
        "--attacks", type=str, default=None,
        help=f"Comma-separated attacks to run, from {list(ATTACK_REGISTRY)} "
             "(default: config phase1.attacks)",
    )
    p.add_argument("--model",       type=str, default=None, help="Override config phase1.model")
    p.add_argument(
        "--variant", type=str, default=None,
        help="Defence-variant suffix selecting a hardened checkpoint (e.g. at_pgd, at_fgsm). "
             "Loads models/checkpoints/<model>_<variant>_eurosat.pt and writes results under "
             "results/<model>_<variant>/ so baseline tables are never touched.",
    )
    p.add_argument("--num_samples", type=int, default=None, help="Override config num_samples (None = full test split pool)")
    p.add_argument("--n_repeats",   type=int, default=None, help="Override config phase1.n_repeats (number of subsets per cell)")
    p.add_argument(
        "--repeat_offset", type=int, default=0,
        help="Skip this many subsets from the start of the canonical sequence before drawing "
             "--n_repeats more (same master seed) — e.g. three runs with --n_repeats 10 at "
             "--repeat_offset 0/10/20 together draw the same 30 subsets one --n_repeats 30 run "
             "would, split across shorter sessions. Non-zero offsets write to "
             "raw_repeatsNN-MM.csv instead of raw.csv so shards don't overwrite each other.",
    )
    p.add_argument("--subset_size", type=int, default=None, help="Override config phase1.subset_size (images per subset)")
    p.add_argument("--batch_size",  type=int, default=None, help="Override config batch_size")
    p.add_argument("--device",      type=str, default=None, help="Override config device (cuda / cpu / auto)")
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
        help="Override config attacks.jsma.gamma (max fraction of pixels JSMA may touch — "
             "lower it for a faster, more L0-constrained attack)",
    )
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    cfg    = load_config(Path(args.config))
    p1_cfg = cfg["phase1"]

    model_name  = args.model       if args.model       is not None else p1_cfg["model"]
    variant     = args.variant
    num_samples = args.num_samples if args.num_samples is not None else p1_cfg.get("num_samples")
    n_repeats   = args.n_repeats   if args.n_repeats   is not None else p1_cfg["n_repeats"]
    subset_size = args.subset_size if args.subset_size is not None else p1_cfg["subset_size"]
    batch_size  = args.batch_size  if args.batch_size  is not None else p1_cfg["batch_size"]
    device      = resolve_device(args.device if args.device is not None else p1_cfg["device"])

    attacks_to_run = (
        [a.strip().lower() for a in args.attacks.split(",")]
        if args.attacks is not None else list(p1_cfg["attacks"])
    )
    unknown = [a for a in attacks_to_run if a not in ATTACK_REGISTRY]
    if unknown:
        raise ValueError(f"Unknown attack(s) {unknown}; choose from {list(ATTACK_REGISTRY)}")

    seed = cfg["seed"]
    set_seed(seed)

    attack_displays = [ATTACK_REGISTRY[a]["display"] for a in attacks_to_run]
    log.info("=" * 60)
    log.info(f"Phase 1 White-box — {' + '.join(attack_displays)} × "
             f"{model_name}{f' [{variant}]' if variant else ''} × EuroSAT")
    log.info(f"  device:        {device}")
    log.info(f"  eval pool:     {num_samples or 'full held-out test split'}")
    log.info(f"  n_repeats:     {n_repeats}")
    log.info(f"  subset_size:   {subset_size}")
    log.info(f"  batch_size:    {batch_size}")
    log.info(f"  seed:          {seed}")
    log.info("=" * 60)

    # ── dataset config ───────────────────────────────────────────────────────
    ds_cfg = cfg["datasets"]["eurosat"]
    mean   = tuple(ds_cfg["mean"])
    std    = tuple(ds_cfg["std"])

    # ── load data (same fixed stratified split used for fine-tuning) ────────
    log.info("Loading EuroSAT test split …")
    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    ft_cfg = cfg["finetune"]["eurosat"]
    _, test_loader = get_eurosat_loaders(
        data_dir=str(data_dir),
        batch_size=batch_size,
        test_fraction=ft_cfg["test_fraction"],
        num_samples=num_samples,
        seed=seed,
    )
    x_pool, y_pool = loader_to_numpy(test_loader)
    log.info(f"  Evaluation pool shape: {x_pool.shape}  labels: {y_pool.shape}")

    # The ordering these labels are indexed by — checked against the
    # checkpoint's manifest below, since a mismatch renumbers every class.
    dataset_classes = classes_from_loader(test_loader)

    # ── draw the 30 fixed repeated subsets ONCE — reused across every attack
    #    and ε so the repeats are paired (design §4.1) ───────────────────────
    subsets = make_repeated_subsets(
        x_pool, y_pool, subset_size=subset_size, n_repeats=n_repeats, master_seed=seed,
        offset=args.repeat_offset,
    )
    offset_label = f", offset {args.repeat_offset}" if args.repeat_offset else ""
    log.info(
        f"  Drew {len(subsets)} subsets of {subset_size} images "
        f"(seeds derived from master seed {seed}{offset_label})"
    )

    # ── load fine-tuned model ────────────────────────────────────────────────
    log.info(f"Loading fine-tuned {model_name} (EuroSAT) …")
    ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_dir"]
    model = load_eurosat_model(
        model_name, ckpt_dir, device, expected_classes=dataset_classes, variant=variant,
    )

    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"  Model params: {n_params:,}")

    # ── build ART classifier ─────────────────────────────────────────────────
    classifier = build_art_classifier(
        model=model,
        mean=mean,
        std=std,
        input_shape=(3, ds_cfg["image_size"], ds_cfg["image_size"]),
        num_classes=ds_cfg["num_classes"],
        device=device,
    )

    # ── clean predictions per subset (computed once, reused by every attack
    #    and ε so we don't re-run inference on the same clean images) ────────
    log.info("Evaluating clean accuracy per subset …")
    t0 = time.perf_counter()
    clean_preds = [np.argmax(classifier.predict(s["x"]), axis=1) for s in subsets]
    clean_accs = [float(np.mean(s["y"] == p)) for s, p in zip(subsets, clean_preds)]
    log.info(
        f"  Clean accuracy: {np.mean(clean_accs)*100:.2f}% ± {np.std(clean_accs)*100:.2f}%  "
        f"({time.perf_counter()-t0:.1f}s)"
    )

    # Last gate before the sweep: a C&W or JSMA run is hours of GPU time, and a
    # setup that scores ~0% here produces a full set of CSVs whose ASR is 0.0 no
    # matter how well the attack worked.
    ft_record = load_finetune_record(
        model_name, REPO_ROOT, cfg["paths"]["results_dir"], variant=variant,
    )
    assert_clean_accuracy(
        measured=float(np.mean(clean_accs)),
        expected=ft_record.get("clean_accuracy") if ft_record else None,
        context=f"{model_name}{f' [{variant}]' if variant else ''} / EuroSAT",
    )

    # Every attack gets its own results/<model>/<attack>/{tables,figures}/
    # folder, so runs made across many (model, attack) combinations stay
    # easy to browse and compare later. Defended checkpoints get their own
    # results/<model>_<variant>/ tree so baseline tables are never clobbered.
    results_root = REPO_ROOT / cfg["paths"]["results_dir"]
    results_name = model_name if not variant else f"{model_name}_{variant}"

    all_rows: list[dict] = []
    summary_frames: list[pd.DataFrame] = []

    # ── one sweep per selected attack ────────────────────────────────────────
    for attack_key in attacks_to_run:
        spec = ATTACK_REGISTRY[attack_key]
        attack_cfg = cfg["attacks"][spec["cfg_key"]]
        if attack_key == "cw":
            if args.cw_max_iter is not None:
                attack_cfg = {**attack_cfg, "max_iter": args.cw_max_iter}
            if args.cw_binary_search_steps is not None:
                attack_cfg = {**attack_cfg, "binary_search_steps": args.cw_binary_search_steps}
        if attack_key == "jsma":
            if args.jsma_theta is not None:
                attack_cfg = {**attack_cfg, "theta": args.jsma_theta}
            if args.jsma_gamma is not None:
                attack_cfg = {**attack_cfg, "gamma": args.jsma_gamma}
        # C&W/JSMA have no eps budget, so their config blocks carry no
        # eps_values; fall back to a single unbounded cell (eps=0.0 is just
        # a label — mean_linf/max_linf/mean_l2/max_l2 in the results report
        # whatever perturbation the attack actually found, unconstrained by
        # any eps).
        eps_values = attack_cfg.get("eps_values", [0.0])

        extra = f"  (max_iter={attack_cfg['max_iter']})" if "max_iter" in attack_cfg else ""
        log.info(f"Starting {spec['display']} ε sweep: {[round(e*255) for e in eps_values]}/255{extra}")

        attack_dir  = results_root / results_name / attack_key
        tables_dir  = attack_dir / "tables"
        figures_dir = attack_dir / "figures"
        tables_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        # Non-zero --repeat_offset means this invocation only covers a slice
        # of the full protocol (see make_repeated_subsets) — tag the outputs
        # with that range so a shard run never overwrites another shard's or
        # the full run's raw.csv/summary.csv. Merge shard raw_*.csv files
        # with pandas.concat and re-run summarise_metrics_by_group over the
        # combined frame to get the real full-n_repeats summary.
        shard_tag = (
            f"_repeats{args.repeat_offset:02d}-{args.repeat_offset + n_repeats - 1:02d}"
            if args.repeat_offset else ""
        )
        if shard_tag:
            log.info(
                f"  --repeat_offset {args.repeat_offset} set: this is a PARTIAL shard "
                f"({n_repeats}/{p1_cfg['n_repeats']} repeats) — outputs tagged '{shard_tag}', "
                "merge all shards before treating the CI as final."
            )

        rows = run_sweep(
            attack_name=spec["display"],
            attack_cls=spec["cls"],
            attack_kwargs_fn=lambda attack_cfg=attack_cfg, spec=spec: spec["kwargs_fn"](attack_cfg),
            eps_values=eps_values,
            classifier=classifier,
            subsets=subsets,
            clean_preds=clean_preds,
            batch_size=batch_size,
            fig_dir=figures_dir,
            prefix="phase1_eurosat",
            raw_csv_path=tables_dir / f"raw{shard_tag}.csv",
        )
        all_rows.extend(rows)

        # ── raw per-subset results CSV (one row per ε × subset) ─────────────
        raw_df = pd.DataFrame(rows)
        raw_df.insert(1, "model",   model_name)
        raw_df.insert(2, "variant", variant or "baseline")
        raw_df.insert(3, "dataset", "EuroSAT")
        raw_df = raw_df[["attack", "model", "variant", "dataset"] +
                         [c for c in raw_df.columns if c not in ("attack", "model", "variant", "dataset")]]

        raw_csv_path = tables_dir / f"raw{shard_tag}.csv"
        raw_df.to_csv(raw_csv_path, index=False)
        log.info(f"  Raw per-subset results ({len(raw_df)} rows) saved -> {raw_csv_path}")

        # ── aggregate the repeats per ε into mean / std / 95% CI ────────────
        summary_df = summarise_metrics_by_group(
            raw_df, group_cols=["attack", "eps", "eps_over_255"], metric_cols=METRIC_COLS,
        )
        summary_df.insert(1, "model",   model_name)
        summary_df.insert(2, "variant", variant or "baseline")
        summary_df.insert(3, "dataset", "EuroSAT")

        summary_csv_path = tables_dir / f"summary{shard_tag}.csv"
        summary_df.to_csv(summary_csv_path, index=False)
        log.info(f"  Aggregated summary (mean ± 95% CI over {n_repeats} repeats) saved -> {summary_csv_path}")

        # ── accuracy vs ε plot (mean ± 95% CI) ───────────────────────────────
        plot_accuracy_vs_eps(
            df=summary_df.sort_values("eps").reset_index(drop=True),
            title=f"Phase 1 — {spec['display']}: {results_name} on EuroSAT (mean ± 95% CI, n={n_repeats})",
            save_path=figures_dir / f"accuracy_vs_eps{shard_tag}.png",
        )

        summary_frames.append(summary_df)

    # ── console summary across every attack run in this invocation ──────────
    summary_df = pd.concat(summary_frames, ignore_index=True)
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
    log.info(f"Phase 1 EuroSAT ({' + '.join(attack_displays)}) complete.")


if __name__ == "__main__":
    main()
