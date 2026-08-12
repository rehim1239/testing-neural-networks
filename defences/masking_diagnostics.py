"""
Gradient-masking diagnostics for adversarially trained checkpoints (D2–D6).

A robustness number from a defended model is only worth quoting once it has
survived the standard battery of evaluation-artefact checks (Athalye et al.
2018; Carlini et al. 2019). This script runs checks D2–D6 from the phase-2
plan §4.6 against one checkpoint and writes a per-check CSV; D1 (PGD robust
accuracy ≤ FGSM robust accuracy at every shared ε) needs no extra compute and
is read off the main sweep's summary tables instead.

  D2  very large budget: FGSM/I-FGSM/PGD at ε = 32/255 — robust accuracy must
      collapse towards 0. A model that stays "robust" at a budget that big is
      masking its gradients, not resisting the attack.
  D3  PGD step curve at ε = 8/255: robust accuracy vs {1,2,5,10,20,40,100}
      steps must plateau by ~40 — otherwise the sweep's PGD-40 was
      under-optimised and the grid overstates robustness.
  D4  PGD random restarts at ε = 8/255: {1,5,10} restarts — more than ~2 pp
      gained from restarts means the loss surface is deceptive and
      single-restart PGD overstates robustness.
  D5  unbounded C&W: a minimum-norm attack with no budget must still reach
      ~100% ASR (with larger mean_l2 than the baseline). ASR well below 100%
      is masking.
  D6  transfer check (defended checkpoints only): adversarial examples
      crafted on the *baseline* checkpoint, evaluated on the defended one.
      The defended model's own white-box PGD must be at least as strong as
      this transfer attack; if transfer wins, the white-box gradients are
      broken. Diagnostic only — it does not change the white-box-only scope.

All checks run on canonical subset 0 (same master seed and subset protocol as
the sweep), so every number here is directly comparable with the grid.

Usage
-----
    python defences/masking_diagnostics.py --model resnet18 --variant at_pgd
    python defences/masking_diagnostics.py --model resnet18 --variant at_fgsm --checks d2,d3
    python defences/masking_diagnostics.py --model resnet18            # baseline, D2-D5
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
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from attacks.white_box.cw import CWL2Attack
from attacks.white_box.fgsm import FGSMAttack, build_art_classifier
from attacks.white_box.ifgsm import IFGSMAttack
from attacks.white_box.pgd import PGDAttack
from models.model_loader import load_eurosat_model
from utils.datasets import classes_from_loader, get_eurosat_loaders, loader_to_numpy
from utils.metrics import summarise_attack
from utils.repeated_sampling import make_repeated_subsets
from utils.sanity import assert_clean_accuracy, load_finetune_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("masking_diagnostics")

EPS_8 = 8 / 255
EPS_32 = 32 / 255
D3_STEPS = [1, 2, 5, 10, 20, 40, 100]
D4_RESTARTS = [1, 5, 10]

# Pass thresholds, stated once so the CSV and the write-up agree.
D2_MAX_ADV_ACC = 0.05    # robust acc at 32/255 must fall below this
D3_PLATEAU_PP = 0.01     # |acc(40 steps) - acc(100 steps)| must be within this
D4_RESTART_GAIN_PP = 0.02  # acc(1 restart) - acc(10 restarts) must be within this
D5_MIN_ASR = 0.95        # unbounded C&W must still succeed at least this often


def run_and_summarise(attack, classifier, x, y, y_pred_clean) -> dict:
    t0 = time.perf_counter()
    x_adv = attack.generate(x, y)
    elapsed = time.perf_counter() - t0
    y_pred_adv = attack.predict(classifier, x_adv)
    row = summarise_attack(
        eps=getattr(attack, "eps", 0.0) or 0.0,
        y_true=y, y_pred_clean=y_pred_clean, y_pred_adv=y_pred_adv,
        x_clean=x, x_adv=x_adv, elapsed_sec=elapsed,
    )
    row["_x_adv"] = x_adv  # for D6's transfer evaluation; stripped before saving
    return row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gradient-masking diagnostics (D2-D6)")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--model", type=str, default="resnet18",
                   choices=["resnet18", "vgg16_bn", "mobilenet_v2"])
    p.add_argument("--variant", type=str, default=None,
                   help="Defence variant to diagnose (e.g. at_pgd, at_fgsm). "
                        "Omit for the baseline checkpoint (D6 is then skipped — "
                        "there is no 'more baseline' source model to transfer from).")
    p.add_argument("--checks", type=str, default=None,
                   help="Comma-separated subset of d2,d3,d4,d5,d6 (default: all applicable)")
    p.add_argument("--subset_idx", type=int, default=0,
                   help="Which canonical subset to run on (default 0, paired with the grid)")
    p.add_argument("--subset_size", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--cw_max_iter", type=int, default=None,
                   help="Override attacks.cw.max_iter (the sweeps ran with 60)")
    p.add_argument("--cw_binary_search_steps", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    p1_cfg = cfg["phase1"]
    ds_cfg = cfg["datasets"]["eurosat"]
    ft_cfg = cfg["finetune"]["eurosat"]
    pgd_cfg = cfg["attacks"]["pgd"]
    cw_cfg = dict(cfg["attacks"]["cw"])
    if args.cw_max_iter is not None:
        cw_cfg["max_iter"] = args.cw_max_iter
    if args.cw_binary_search_steps is not None:
        cw_cfg["binary_search_steps"] = args.cw_binary_search_steps

    seed = cfg["seed"]
    batch_size = args.batch_size or p1_cfg["batch_size"]
    subset_size = args.subset_size or p1_cfg["subset_size"]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    all_checks = ["d2", "d3", "d4", "d5"] + (["d6"] if args.variant else [])
    checks = ([c.strip().lower() for c in args.checks.split(",")]
              if args.checks else all_checks)
    unknown = [c for c in checks if c not in ("d2", "d3", "d4", "d5", "d6")]
    if unknown:
        raise SystemExit(f"Unknown checks {unknown}")
    if "d6" in checks and not args.variant:
        raise SystemExit("d6 (transfer check) needs --variant: it crafts examples on the "
                         "baseline and evaluates them on the defended checkpoint.")

    results_name = args.model if not args.variant else f"{args.model}_{args.variant}"
    log.info("=" * 60)
    log.info(f"Masking diagnostics — {results_name}, checks: {', '.join(c.upper() for c in checks)}")
    log.info("=" * 60)

    # ── data: canonical subset ───────────────────────────────────────────────
    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    _, test_loader = get_eurosat_loaders(
        data_dir=str(data_dir), batch_size=batch_size,
        test_fraction=ft_cfg["test_fraction"], seed=seed,
    )
    x_pool, y_pool = loader_to_numpy(test_loader)
    subsets = make_repeated_subsets(
        x_pool, y_pool, subset_size=subset_size,
        n_repeats=args.subset_idx + 1, master_seed=seed,
    )
    x, y = subsets[args.subset_idx]["x"], subsets[args.subset_idx]["y"]
    classes = classes_from_loader(test_loader)

    # ── model under diagnosis ────────────────────────────────────────────────
    ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_dir"]
    model = load_eurosat_model(args.model, ckpt_dir, device,
                               expected_classes=classes, variant=args.variant)
    classifier = build_art_classifier(
        model=model, mean=tuple(ds_cfg["mean"]), std=tuple(ds_cfg["std"]),
        input_shape=(3, ds_cfg["image_size"], ds_cfg["image_size"]),
        num_classes=ds_cfg["num_classes"], device=device,
    )
    y_pred_clean = np.argmax(classifier.predict(x), axis=1)
    ft_record = load_finetune_record(args.model, REPO_ROOT, cfg["paths"]["results_dir"],
                                     variant=args.variant)
    assert_clean_accuracy(
        measured=float(np.mean(y == y_pred_clean)),
        expected=ft_record.get("clean_accuracy") if ft_record else None,
        context=f"{results_name} / diagnostics subset {args.subset_idx}",
    )

    rows: list[dict] = []

    def record(check: str, setting: str, row: dict, passed: bool | None, criterion: str) -> None:
        row = {k: v for k, v in row.items() if not k.startswith("_")}
        rows.append({"check": check, "setting": setting, **row,
                     "passed": passed, "criterion": criterion})
        verdict = "-" if passed is None else ("PASS" if passed else "FAIL")
        log.info(f"  [{check}] {setting}: adv_acc={row['adv_acc']*100:.2f}%  "
                 f"asr={row['asr']*100:.2f}%  mean_l2={row['mean_l2']:.4f}  [{verdict}]")

    # ── D2: very large budget ────────────────────────────────────────────────
    if "d2" in checks:
        log.info(f"D2 — FGSM/I-FGSM/PGD at eps=32/255 (robust acc must fall below "
                 f"{D2_MAX_ADV_ACC*100:.0f}%)")
        d2_attacks = {
            "FGSM":   FGSMAttack(classifier, eps=EPS_32, batch_size=batch_size),
            "I-FGSM": IFGSMAttack(classifier, eps=EPS_32,
                                  max_iter=cfg["attacks"]["ifgsm"]["max_iter"],
                                  batch_size=batch_size),
            "PGD":    PGDAttack(classifier, eps=EPS_32, max_iter=pgd_cfg["max_iter"],
                                eps_step=EPS_32 / 8, batch_size=batch_size),
        }
        for name, attack in d2_attacks.items():
            row = run_and_summarise(attack, classifier, x, y, y_pred_clean)
            record("D2", f"{name} @ 32/255", row,
                   passed=row["adv_acc"] <= D2_MAX_ADV_ACC,
                   criterion=f"adv_acc <= {D2_MAX_ADV_ACC}")

    # ── D3: PGD step curve ───────────────────────────────────────────────────
    if "d3" in checks:
        log.info(f"D3 — PGD step curve at eps=8/255, steps {D3_STEPS}")
        step_accs: dict[int, float] = {}
        for steps in D3_STEPS:
            attack = PGDAttack(classifier, eps=EPS_8, max_iter=steps,
                               eps_step=pgd_cfg["eps_step"], batch_size=batch_size)
            row = run_and_summarise(attack, classifier, x, y, y_pred_clean)
            step_accs[steps] = row["adv_acc"]
            record("D3", f"PGD {steps} steps @ 8/255", row, passed=None,
                   criterion="see D3 plateau row")
        plateau = abs(step_accs[40] - step_accs[100]) <= D3_PLATEAU_PP
        rows.append({
            "check": "D3", "setting": "plateau (40 vs 100 steps)",
            "adv_acc": step_accs[100], "asr": np.nan, "mean_l2": np.nan,
            "passed": plateau,
            "criterion": f"|acc(40)-acc(100)| <= {D3_PLATEAU_PP} "
                         f"(observed {abs(step_accs[40]-step_accs[100]):.4f})",
        })
        log.info(f"  [D3] plateau check: {'PASS' if plateau else 'FAIL'}")

    # ── D4: PGD random restarts ──────────────────────────────────────────────
    if "d4" in checks:
        log.info(f"D4 — PGD restarts at eps=8/255, restarts {D4_RESTARTS}")
        restart_accs: dict[int, float] = {}
        for restarts in D4_RESTARTS:
            attack = PGDAttack(classifier, eps=EPS_8, max_iter=pgd_cfg["max_iter"],
                               eps_step=pgd_cfg["eps_step"], num_random_init=restarts,
                               batch_size=batch_size)
            row = run_and_summarise(attack, classifier, x, y, y_pred_clean)
            restart_accs[restarts] = row["adv_acc"]
            record("D4", f"PGD {restarts} restart(s) @ 8/255", row, passed=None,
                   criterion="see D4 gain row")
        gain = restart_accs[1] - restart_accs[max(D4_RESTARTS)]
        ok = gain <= D4_RESTART_GAIN_PP
        rows.append({
            "check": "D4", "setting": f"restart gain (1 vs {max(D4_RESTARTS)})",
            "adv_acc": restart_accs[max(D4_RESTARTS)], "asr": np.nan, "mean_l2": np.nan,
            "passed": ok,
            "criterion": f"acc(1)-acc({max(D4_RESTARTS)}) <= {D4_RESTART_GAIN_PP} "
                         f"(observed {gain:.4f})",
        })
        log.info(f"  [D4] restart-gain check: {'PASS' if ok else 'FAIL'}")

    # ── D5: unbounded C&W ────────────────────────────────────────────────────
    if "d5" in checks:
        log.info(f"D5 — unbounded C&W (max_iter={cw_cfg['max_iter']}, "
                 f"bss={cw_cfg.get('binary_search_steps', 9)}) — ASR must stay "
                 f">= {D5_MIN_ASR*100:.0f}%")
        attack = CWL2Attack(
            classifier,
            confidence=cw_cfg.get("confidence", 0.0),
            max_iter=cw_cfg["max_iter"],
            learning_rate=cw_cfg["learning_rate"],
            binary_search_steps=cw_cfg.get("binary_search_steps", 9),
            initial_const=cw_cfg.get("initial_const", 0.01),
            batch_size=cw_cfg.get("batch_size", 32),
        )
        row = run_and_summarise(attack, classifier, x, y, y_pred_clean)
        record("D5", "C&W unbounded", row,
               passed=row["asr"] >= D5_MIN_ASR,
               criterion=f"asr >= {D5_MIN_ASR}")

    # ── D6: transfer from the baseline checkpoint ────────────────────────────
    if "d6" in checks:
        log.info("D6 — transfer: PGD-40 @ 8/255 crafted on the baseline, evaluated "
                 "on the defended checkpoint (white-box must be at least as strong)")
        base_model = load_eurosat_model(args.model, ckpt_dir, device,
                                        expected_classes=classes, variant=None)
        base_classifier = build_art_classifier(
            model=base_model, mean=tuple(ds_cfg["mean"]), std=tuple(ds_cfg["std"]),
            input_shape=(3, ds_cfg["image_size"], ds_cfg["image_size"]),
            num_classes=ds_cfg["num_classes"], device=device,
        )
        pgd_kwargs = dict(eps=EPS_8, max_iter=pgd_cfg["max_iter"],
                          eps_step=pgd_cfg["eps_step"], batch_size=batch_size)

        transfer_attack = PGDAttack(base_classifier, **pgd_kwargs)
        t0 = time.perf_counter()
        x_adv_transfer = transfer_attack.generate(x)
        elapsed = time.perf_counter() - t0
        # Crafted on the baseline, *evaluated on the defended model*.
        y_pred_transfer = np.argmax(classifier.predict(x_adv_transfer), axis=1)
        transfer_row = summarise_attack(
            eps=EPS_8, y_true=y, y_pred_clean=y_pred_clean, y_pred_adv=y_pred_transfer,
            x_clean=x, x_adv=x_adv_transfer, elapsed_sec=elapsed,
        )

        whitebox_attack = PGDAttack(classifier, **pgd_kwargs)
        whitebox_row = run_and_summarise(whitebox_attack, classifier, x, y, y_pred_clean)

        ok = whitebox_row["adv_acc"] <= transfer_row["adv_acc"]
        record("D6", "transfer (crafted on baseline)", transfer_row, passed=None,
               criterion="see D6 white-box row")
        record("D6", "white-box (crafted on defended)", whitebox_row, passed=ok,
               criterion="white-box adv_acc <= transfer adv_acc")

    # ── save ─────────────────────────────────────────────────────────────────
    out_dir = (REPO_ROOT / cfg["paths"]["results_dir"] / results_name
               / "diagnostics" / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.insert(0, "model", args.model)
    df.insert(1, "variant", args.variant or "baseline")
    df.insert(2, "subset_idx", args.subset_idx)
    out_path = out_dir / "masking_diagnostics.csv"
    df.to_csv(out_path, index=False)
    log.info(f"Diagnostics table ({len(df)} rows) saved -> {out_path}")

    judged = df[df["passed"].notna()]
    n_fail = int((~judged["passed"].astype(bool)).sum())
    if n_fail:
        log.warning(
            f"{n_fail}/{len(judged)} checks FAILED — report this checkpoint as showing "
            f"gradient masking on those criteria, not robustness. (For at_fgsm, failure "
            f"here is the expected catastrophic-overfitting result.)"
        )
    else:
        log.info(f"All {len(judged)} judged checks passed.")


if __name__ == "__main__":
    main()
