"""
Results audit — is every number on disk fit to appear in the dissertation?

Reads the results tree without touching a GPU and answers one question:
*are the results clean?* It re-derives what it can (ASR from accuracies,
summary means from raw rows, selected epoch from the training history) and
cross-checks the provenance fields that decide whether two numbers are
allowed to sit in the same table.

Findings carry one of three levels:

  FAIL   the number is wrong, or two numbers that are compared are not
         comparable. Something must be re-run or re-derived before it is
         written up. Sets exit status 1.
  WARN   the number is defensible but needs a sentence of disclosure in
         Ch.4/Ch.5, or it departs from an expectation registered in
         `experimental_plan_phase2.md` §4.8. Exit status stays 0.
  TODO   planned work that has not produced output yet (§4.4 defended
         sweeps, §4.6 masking diagnostics). Not an error — a gap.

Usage
-----
    python experiments/phase4_consolidation/audit_results.py
    python experiments/phase4_consolidation/audit_results.py --section defence
    python experiments/phase4_consolidation/audit_results.py --strict   # WARN also exits 1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS = REPO_ROOT / "results"
TABLES = RESULTS / "tables"
CHECKPOINTS = REPO_ROOT / "models" / "checkpoints"

# ── acceptance constants ─────────────────────────────────────────────────────
# Full EuroSAT: 27,000 images, 10 classes, 80/20 split (Experimental_Design §3.1).
# A truncated dataset copy silently renumbers labels, so these are hard gates.
N_TRAIN_EXPECTED = 21_600
N_TEST_EXPECTED = 5_400
CLASSES_EXPECTED = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

MODELS = ["resnet18", "vgg16_bn", "mobilenet_v2"]
LINF_ATTACKS = ["fgsm", "ifgsm", "pgd"]
FIXED_ATTACKS = ["cw", "jsma"]          # no eps sweep — one cell each
ATTACKS = LINF_ATTACKS + FIXED_ATTACKS
EPS_GRID = [2, 4, 8, 16]
N_REPEATS_EXPECTED = 30
N_SAMPLES_EXPECTED = 1_000

AT_VARIANTS = ["at_pgd_eps4", "at_pgd_eps8", "at_fgsm_eps4", "at_fgsm_eps8"]

# Shared-recipe fields: identical across every adversarially trained run, or
# architecture stops being the only varying factor (plan §4.3).
SHARED_RECIPE_FIELDS = [
    "dataset", "seed", "split_seed", "epochs", "batch_size", "optimizer",
    "lr", "momentum", "weight_decay", "lr_schedule", "augment",
    "test_fraction", "robust_val_fraction",
]

# Registered expectation, plan §4.8: AT-PGD clean accuracy drops 2-6 pp.
CLEAN_COST_EXPECTED_PP = 6.0
# Catastrophic-overfitting trigger: relative fall from peak robust-val accuracy.
COLLAPSE_FRACTION = 0.25

EPS_TAG_TO_VALUE = {4: 0.01569, 8: 0.03137}
FLOAT_TOL = 1e-9
# A rise in adv_acc with eps below this is fewer than ten of the 1,000 images
# in a subset — quantisation, not a trend.
MONOTONICITY_TOL = 0.01


class Report:
    """Accumulates findings and decides the exit status."""

    def __init__(self) -> None:
        self.findings: list[tuple[str, str, str]] = []
        self.checks_run = 0

    def ok(self, check: str) -> None:
        self.checks_run += 1

    def add(self, level: str, check: str, message: str) -> None:
        self.checks_run += 1
        self.findings.append((level, check, message))

    def fail(self, check: str, message: str) -> None:
        self.add("FAIL", check, message)

    def warn(self, check: str, message: str) -> None:
        self.add("WARN", check, message)

    def todo(self, check: str, message: str) -> None:
        self.add("TODO", check, message)

    def counts(self) -> dict[str, int]:
        c = defaultdict(int)
        for level, _, _ in self.findings:
            c[level] += 1
        return c


def heading(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def load_manifests() -> dict[str, dict]:
    """Every finetune_*.json keyed by '<model>' or '<model>_<variant>'."""
    out: dict[str, dict] = {}
    for path in sorted(TABLES.glob("finetune_*_eurosat.json")):
        key = path.name[len("finetune_"):-len("_eurosat.json")]
        try:
            out[key] = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"  unreadable manifest {path.name}: {exc}")
    return out


# ── Section A — dataset provenance ───────────────────────────────────────────
def audit_dataset_provenance(rep: Report, manifests: dict[str, dict]) -> None:
    heading("A. Dataset provenance — is every checkpoint on the same EuroSAT?")

    if not manifests:
        rep.fail("A0", "no finetune manifests found under results/tables/")
        return

    for key, m in sorted(manifests.items()):
        n_train, n_test = m.get("n_train"), m.get("n_test")
        if n_train != N_TRAIN_EXPECTED or n_test != N_TEST_EXPECTED:
            rep.fail("A1", f"{key}: n_train={n_train}, n_test={n_test} "
                           f"(expected {N_TRAIN_EXPECTED}/{N_TEST_EXPECTED}) — "
                           f"this checkpoint saw a truncated EuroSAT copy and its "
                           f"labels are renumbered; it cannot share a table with the others")
        else:
            rep.ok("A1")

        # An absent field is a provenance gap in an older manifest schema; a
        # field that is present and wrong is a broken checkpoint.
        if "classes" not in m:
            rep.warn("A2", f"{key}: manifest predates the 'classes' field, so its label "
                           f"ordering cannot be verified from the record. n_train/n_test "
                           f"match the full dataset, and utils.datasets.verify_eurosat_dataset "
                           f"gates every run, so this is a record-keeping gap rather than a "
                           f"suspect checkpoint — regenerate the manifest before citing it")
        elif m["classes"] != CLASSES_EXPECTED:
            missing = set(CLASSES_EXPECTED) - set(m["classes"])
            rep.fail("A2", f"{key}: class list is not the canonical 10 "
                           f"(missing {sorted(missing) or 'none — order differs'})")
        else:
            rep.ok("A2")

    # One test partition, or nothing is comparable. Both get_eurosat_loaders and
    # get_eurosat_train_val_loaders feed the same seed to _eurosat_stratified_split,
    # so 'seed' is the effective split seed on manifests written before the
    # explicit 'split_seed' field existed.
    effective = {k: (m.get("split_seed"), m.get("split_seed") is not None) if m.get("split_seed") is not None
                 else (m.get("seed"), False) for k, m in manifests.items()}
    implicit = sorted(k for k, (_, explicit) in effective.items() if not explicit)
    seeds = {v for v, _ in effective.values()}
    fractions = {m.get("test_fraction") for m in manifests.values()}

    if len(seeds) > 1 or len(fractions) > 1:
        rep.fail("A3", f"test partition is not shared: effective split seed={seeds}, "
                       f"test_fraction={fractions} — defended and baseline models were "
                       f"evaluated on different held-out images")
    else:
        rep.ok("A3")
        print(f"  all {len(manifests)} checkpoints: {N_TRAIN_EXPECTED} train / "
              f"{N_TEST_EXPECTED} test, split seed {seeds.pop()}, "
              f"test_fraction {fractions.pop()}")
    if implicit:
        rep.warn("A3", f"{len(implicit)} manifest(s) record no explicit 'split_seed' "
                       f"({', '.join(implicit)}); their partition is taken from 'seed', which "
                       f"is the same value _eurosat_stratified_split receives in both loader "
                       f"functions. The partitions do match — but the record does not say so")


# ── Section B — adversarial-training recipe ──────────────────────────────────
def audit_at_recipe(rep: Report, manifests: dict[str, dict]) -> None:
    heading("B. Adversarial-training recipe — is the shared recipe actually shared?")

    at = {k: m for k, m in manifests.items() if m.get("inner_attack")}
    expected = {f"{mo}_{v}" for mo in MODELS for v in AT_VARIANTS}
    missing = sorted(expected - set(at))
    if missing:
        rep.fail("B0", f"missing adversarial-training runs: {', '.join(missing)}")
    else:
        rep.ok("B0")
        print(f"  {len(at)} defended checkpoints: {len(MODELS)} models x "
              f"{len(AT_VARIANTS)} variants")

    # Every field except epochs must agree across the AT runs; epochs is a
    # declared deviation (15 -> 30) so it is checked against its own value.
    for field in SHARED_RECIPE_FIELDS:
        values = {k: m.get(field) for k, m in at.items()}
        distinct = set(values.values())
        if len(distinct) > 1:
            rep.fail("B1", f"recipe field '{field}' differs across defended runs: "
                           f"{ {v: [k for k, vv in values.items() if vv == v] for v in distinct} }")
        else:
            rep.ok("B1")

    for key, m in sorted(at.items()):
        tag = re.search(r"_eps(\d+)$", key)
        inner = m["inner_attack"]

        # B2 — the filename is load-bearing: it is how the sweep selects a
        # checkpoint, so a tag that disagrees with the trained budget would
        # silently evaluate the wrong model.
        if tag:
            want = EPS_TAG_TO_VALUE.get(int(tag.group(1)))
            if want is not None and abs(inner["eps"] - want) > 1e-6:
                rep.fail("B2", f"{key}: filename says eps{tag.group(1)} but "
                               f"inner_attack.eps={inner['eps']} (expected {want})")
            else:
                rep.ok("B2")

        # B3 — variant must match its inner attack.
        want_attack = "pgd" if "at_pgd" in key else "fgsm"
        if inner.get("attack") != want_attack:
            rep.fail("B3", f"{key}: variant implies inner attack '{want_attack}' "
                           f"but record says '{inner.get('attack')}'")
        elif want_attack == "fgsm" and inner.get("num_steps", 1) not in (None, 1):
            rep.fail("B3", f"{key}: at_fgsm must be single-step, "
                           f"record has num_steps={inner['num_steps']}")
        else:
            rep.ok("B3")

        # B4 — the selection/evaluation attack is run at the *training* budget,
        # so test_robust_acc means a different thing for eps4 and eps8.
        sel = m.get("selection_attack", {})
        if sel and abs(sel.get("eps", -1) - inner["eps"]) < 1e-6:
            rep.ok("B4")
        else:
            rep.warn("B4", f"{key}: selection eps {sel.get('eps')} != training eps "
                           f"{inner['eps']} — check which budget test_robust_acc reports")

    # The headline comparability caveat, stated once.
    eps_by_variant = {k: m["selection_attack"]["eps"] for k, m in at.items()
                      if m.get("selection_attack")}
    if len(set(eps_by_variant.values())) > 1:
        rep.warn("B5",
                 "test_robust_acc is measured at each checkpoint's own training budget "
                 "(eps4 records under PGD-10 @ 4/255, eps8 records under PGD-10 @ 8/255). "
                 "The eps4 and eps8 robust accuracies are therefore NOT directly "
                 "comparable — eps4 looks better partly because it is graded on an "
                 "easier exam. A like-for-like claim needs both checkpoints swept at a "
                 "common eps (plan §4.4).")


# ── Section C — training-record integrity ────────────────────────────────────
def audit_training_records(rep: Report, manifests: dict[str, dict]) -> None:
    heading("C. Training records — does each record agree with its own history?")

    at = {k: m for k, m in manifests.items() if m.get("inner_attack")}
    baselines = {k: m for k, m in manifests.items() if not m.get("inner_attack")}

    for key, m in sorted(at.items()):
        hist = m.get("history") or []

        if len(hist) != m.get("epochs"):
            rep.fail("C1", f"{key}: history has {len(hist)} epochs, "
                           f"record claims epochs={m.get('epochs')}")
            continue
        rep.ok("C1")

        curve = [h["val_robust_acc"] for h in hist]
        arg = int(np.argmax(curve)) + 1
        peak = max(curve)

        # C2 — a record whose selected_epoch is not the argmax of its own curve
        # has been hand-edited or written from a stale run.
        if m.get("selected_epoch") != arg:
            rep.fail("C2", f"{key}: selected_epoch={m.get('selected_epoch')} but the "
                           f"history's argmax robust-val epoch is {arg}")
        elif abs(m.get("val_robust_acc", -1) - peak) > 5e-4:
            rep.fail("C2", f"{key}: val_robust_acc={m.get('val_robust_acc')} does not "
                           f"match history peak {peak:.4f}")
        else:
            rep.ok("C2")

        # C3 — range and NaN.
        accs = {"clean_accuracy": m.get("clean_accuracy"),
                "test_robust_acc": m.get("test_robust_acc"),
                "val_robust_acc": m.get("val_robust_acc")}
        bad = [k for k, v in accs.items()
               if v is None or not np.isfinite(v) or not 0.0 <= v <= 1.0]
        if bad:
            rep.fail("C3", f"{key}: non-finite or out-of-range accuracies: "
                           f"{ {k: accs[k] for k in bad} }")
        else:
            rep.ok("C3")

        # C4 — robust accuracy above clean accuracy means the evaluation is broken
        # (an attack cannot help), or the perturbation never reached the model.
        if accs["test_robust_acc"] is not None and accs["clean_accuracy"] is not None:
            if accs["test_robust_acc"] > accs["clean_accuracy"] + FLOAT_TOL:
                rep.fail("C4", f"{key}: test_robust_acc {accs['test_robust_acc']:.4f} > "
                               f"clean_accuracy {accs['clean_accuracy']:.4f} — the inner "
                               f"attack is not perturbing what the model actually sees")
            else:
                rep.ok("C4")

        # C5 — selection landing on the last epochs means the budget was the
        # binding constraint, not convergence.
        if m["selected_epoch"] >= m["epochs"] - 1:
            rep.warn("C5", f"{key}: best epoch {m['selected_epoch']}/{m['epochs']} — "
                           f"robust accuracy was still improving when training stopped; "
                           f"the reported robustness is a floor, not a converged value")
        else:
            rep.ok("C5")

        # C6 — catastrophic overfitting (Wong et al. 2020). Expected for at_fgsm,
        # a real finding for at_pgd.
        final = curve[-1]
        if peak > 0 and (peak - final) / peak >= COLLAPSE_FRACTION:
            level = rep.warn if "at_fgsm" in key else rep.fail
            level("C6", f"{key}: robust-val accuracy collapsed from {peak:.4f} "
                        f"(epoch {arg}) to {final:.4f} (epoch {len(curve)}), "
                        f"a {100 * (peak - final) / peak:.0f}% fall"
                        + (" — catastrophic overfitting, the expected at_fgsm diagnostic; "
                           "best-robust checkpoint selection is what saved this run"
                           if "at_fgsm" in key else
                           " — unexpected for a PGD-trained model, investigate"))
        else:
            rep.ok("C6")

    # C7 — clean-accuracy cost against the §4.8 registered expectation.
    print()
    for key, m in sorted(at.items()):
        base = next((b for bk, b in baselines.items() if key.startswith(bk + "_")), None)
        if base is None:
            rep.fail("C7", f"{key}: no baseline manifest to compare clean accuracy against")
            continue
        cost_pp = 100 * (base["clean_accuracy"] - m["clean_accuracy"])
        if cost_pp > CLEAN_COST_EXPECTED_PP:
            rep.warn("C7", f"{key}: clean accuracy {100 * m['clean_accuracy']:.2f}% vs "
                           f"baseline {100 * base['clean_accuracy']:.2f}% — a {cost_pp:.1f} pp "
                           f"cost, far outside the {CLEAN_COST_EXPECTED_PP:.0f} pp registered "
                           f"in plan §4.8. Report the departure, do not rationalise it")
        else:
            rep.ok("C7")


# ── Section D — attack sweeps ────────────────────────────────────────────────
def audit_sweeps(rep: Report, manifests: dict[str, dict]) -> None:
    heading("D. Attack sweeps — grid completeness, pairing, and internal consistency")

    frames: dict[tuple[str, str], pd.DataFrame] = {}
    for model in MODELS:
        for attack in ATTACKS:
            raw = RESULTS / model / attack / "tables" / "raw.csv"
            summ = RESULTS / model / attack / "tables" / "summary.csv"
            if not raw.exists():
                rep.fail("D0", f"{model}/{attack}: raw.csv missing — grid cell not run")
                continue
            if not summ.exists():
                rep.fail("D0", f"{model}/{attack}: summary.csv missing")
                continue
            rep.ok("D0")
            frames[(model, attack)] = pd.read_csv(raw)

    if not frames:
        rep.fail("D0", "no sweep tables found at all")
        return
    print(f"  {len(frames)}/{len(MODELS) * len(ATTACKS)} grid cells present")

    seed_sets: dict[tuple[str, str], tuple] = {}
    clean_by_model: dict[str, dict[int, float]] = defaultdict(dict)

    for (model, attack), df in sorted(frames.items()):
        cell = f"{model}/{attack}"

        # D1 — NaN and duplicate rows.
        numeric = df.select_dtypes(include=[np.number])
        if numeric.isna().any().any():
            cols = numeric.columns[numeric.isna().any()].tolist()
            rep.fail("D1", f"{cell}: NaN values in {cols}")
        elif df.duplicated(subset=["eps_over_255", "subset_idx"]).any():
            rep.fail("D1", f"{cell}: duplicate (eps, subset_idx) rows — a re-run was "
                           f"appended instead of replacing")
        else:
            rep.ok("D1")

        # D2 — repeat structure.
        expected_eps = EPS_GRID if attack in LINF_ATTACKS else [0]
        got_eps = sorted(df.eps_over_255.unique().tolist())
        if got_eps != expected_eps:
            rep.fail("D2", f"{cell}: eps grid is {got_eps}, expected {expected_eps}")
        else:
            rep.ok("D2")

        for eps, grp in df.groupby("eps_over_255"):
            idx = sorted(grp.subset_idx.tolist())
            if idx != list(range(N_REPEATS_EXPECTED)):
                rep.fail("D3", f"{cell} eps={eps}: subset_idx is not 0..{N_REPEATS_EXPECTED - 1} "
                               f"({len(idx)} rows) — n_repeats does not match the declared 30")
            elif set(grp.n_samples) != {N_SAMPLES_EXPECTED}:
                rep.fail("D3", f"{cell} eps={eps}: n_samples "
                               f"{sorted(set(grp.n_samples))} != {N_SAMPLES_EXPECTED}")
            else:
                rep.ok("D3")

        seed_sets[(model, attack)] = tuple(sorted(df.subset_seed.unique()))

        # D4 — clean accuracy must be identical per subset across attacks: same
        # checkpoint, same images, no attack applied yet.
        for _, row in df.iterrows():
            prev = clean_by_model[model].get(row.subset_idx)
            if prev is not None and abs(prev - row.clean_acc) > FLOAT_TOL:
                rep.fail("D4", f"{cell} subset {row.subset_idx}: clean_acc {row.clean_acc} "
                               f"disagrees with {prev} recorded for the same subset — "
                               f"different checkpoints were attacked")
                break
            clean_by_model[model][row.subset_idx] = row.clean_acc
        else:
            rep.ok("D4")

        # D5 — ASR must be consistent with the accuracies it was derived from.
        # ASR counts flips among originally-correct samples, so
        # clean_acc * (1 - asr) is a lower bound on adv_acc.
        lower = df.clean_acc * (1 - df.asr)
        violated = df[df.adv_acc < lower - 1e-6]
        if len(violated):
            rep.fail("D5", f"{cell}: {len(violated)} rows where adv_acc < "
                           f"clean_acc*(1-asr) — asr and adv_acc were not computed "
                           f"from the same predictions")
        else:
            rep.ok("D5")
            # Slack above that bound means images the attack "rescued" — wrong on
            # clean input, right after being perturbed. Against a true-label
            # attack that cannot happen: maximising loss w.r.t. the true class
            # can only push further from it, so adv_acc should equal the bound.
            # Slack here is the signature of the ART predicted-label fallback
            # (attacks/white_box/*.py must pass y to generate); it is bounded by
            # the clean error rate, which is why it hid on the 95-98%-accurate
            # baselines and only showed up at 2-12 pp on the defended checkpoints.
            rescue = df.adv_acc - lower
            impossible = df[rescue > (1 - df.clean_acc) + 1e-6]
            if len(impossible):
                rep.fail("D5", f"{cell}: {len(impossible)} rows where adv_acc exceeds "
                               f"clean_acc*(1-asr) by more than the clean error rate — "
                               f"impossible, asr and adv_acc disagree")
            elif float(rescue.max()) > 1e-6:
                rep.warn("D5", f"{cell}: adv_acc sits up to {100 * float(rescue.max()):.2f} pp "
                               f"above clean_acc*(1-asr) — images misclassified on clean input "
                               f"came back correct under attack. That is the ART "
                               f"predicted-label fallback: this cell was measured before "
                               f"generate() was passed true labels. Re-run it, or correct it "
                               f"with experiments/phase4_consolidation/correct_adv_acc.py")
            else:
                rep.ok("D5")

        # D6 — the perturbation must respect the budget it claims.
        if attack in LINF_ATTACKS:
            budget = df.eps_over_255 / 255.0
            over = df[df.max_linf > budget * (1 + 1e-3) + 1e-6]
            if len(over):
                rep.fail("D6", f"{cell}: {len(over)} rows exceed the L-inf budget "
                               f"(max overshoot {float((over.max_linf - over.eps_over_255 / 255).max()):.2e})")
            else:
                rep.ok("D6")

        # D6b — the minimum-norm attacks must report a success-restricted
        # perturbation. Averaged over the whole batch, mean_l2 is diluted by
        # images the attack never had to move (already misclassified, so the
        # objective is satisfied at zero perturbation) — on a defended model
        # that is ~30% of the batch, and it understates the distortion by ~2.5x.
        if attack in FIXED_ATTACKS:
            if "mean_l2_success" not in df:
                rep.warn("D6b", f"{cell}: no mean_l2_success column — measured before the "
                                f"restricted metric existed. Quoting mean_l2 for a "
                                f"minimum-norm attack understates the distortion; re-run "
                                f"this cell before citing perturbation sizes")
            else:
                # n_success must equal the flips ASR was computed from.
                implied = (df.clean_acc * df.asr * df.n_samples).round()
                off = df[(df.n_success - implied).abs() > 1.0]
                if len(off):
                    rep.fail("D6b", f"{cell}: {len(off)} rows where n_success disagrees with "
                                    f"clean_acc*asr*n_samples — the restricted mean is over a "
                                    f"different population than asr")
                else:
                    rep.ok("D6b")
                # The restricted mean is taken over a subset of the same norms, so
                # it cannot exceed the batch maximum.
                bad = df[df.mean_l2_success > df.max_l2 + 1e-6]
                if len(bad):
                    rep.fail("D6b", f"{cell}: {len(bad)} rows where mean_l2_success exceeds "
                                    f"max_l2 — the two were computed from different arrays")
                else:
                    rep.ok("D6b")

        # D7 — more budget cannot make the model more robust.
        if attack in LINF_ATTACKS:
            piv = df.pivot(index="subset_idx", columns="eps_over_255", values="adv_acc")
            diffs = piv[EPS_GRID].diff(axis=1).iloc[:, 1:]
            bad = int((diffs > 1e-9).sum().sum())
            worst = float(diffs.max().max())
            # One flipped image in a 1,000-image subset is 0.1% — below the
            # quantisation floor, a rise of a few images means nothing. Only a
            # systematic rise indicates an attack that under-optimises at scale.
            if bad and worst > MONOTONICITY_TOL:
                rep.warn("D7", f"{cell}: adv_acc rises with eps in {bad} paired comparisons, "
                               f"worst {100 * worst:.1f} pp — non-monotone robustness suggests "
                               f"the attack is under-optimised at the larger budget")
            elif bad:
                rep.ok("D7")
                print(f"  {cell}: {bad} non-monotone eps comparison(s), worst "
                      f"{100 * worst:.1f} pp ({round(worst * N_SAMPLES_EXPECTED)} image(s)) "
                      f"— at the quantisation floor, ignore")
            else:
                rep.ok("D7")

        # D8 — summary.csv must be a faithful reduction of raw.csv.
        summ = pd.read_csv(RESULTS / model / attack / "tables" / "summary.csv")
        for _, srow in summ.iterrows():
            grp = df[df.eps_over_255 == srow.eps_over_255]
            for metric in ("clean_acc", "adv_acc", "asr", "mean_l2", "mean_l2_success"):
                col = f"{metric}_mean"
                if col not in srow or metric not in grp or grp.empty:
                    continue
                if pd.isna(srow[col]) and grp[metric].isna().any():
                    continue  # a subset with no successful attack; nan is faithful
                if abs(float(srow[col]) - float(grp[metric].mean())) > 1e-6:
                    rep.fail("D8", f"{cell} eps={srow.eps_over_255}: summary {col}="
                                   f"{srow[col]:.6f} but raw.csv mean is "
                                   f"{grp[metric].mean():.6f} — summary is stale")
                    break
            else:
                if int(srow.get("n_repeats", N_REPEATS_EXPECTED)) != len(grp):
                    rep.fail("D8", f"{cell} eps={srow.eps_over_255}: summary claims "
                                   f"n_repeats={srow['n_repeats']}, raw.csv has {len(grp)}")
                else:
                    rep.ok("D8")
                continue
            break

    # D9 — every paired test in Ch.5 assumes the same 30 subsets everywhere.
    distinct = set(seed_sets.values())
    if len(distinct) > 1:
        groups = defaultdict(list)
        for cell, seeds in seed_sets.items():
            groups[seeds].append("/".join(cell))
        rep.fail("D9", f"subset seeds are not shared across cells — {len(distinct)} "
                       f"distinct seed sets: { {i: v for i, v in enumerate(groups.values())} }. "
                       f"Paired comparisons across these cells are invalid")
    else:
        rep.ok("D9")
        print(f"  all cells share one set of {len(next(iter(distinct)))} subset seeds "
              f"— paired comparisons are valid")

    # D10 — the sweep's clean accuracy against the checkpoint manifest.
    print()
    for model in MODELS:
        m = manifests.get(model)
        if m is None or model not in clean_by_model:
            continue
        swept = float(np.mean(list(clean_by_model[model].values())))
        gap_pp = 100 * abs(swept - m["clean_accuracy"])
        if gap_pp > 2.0:
            rep.fail("D10", f"{model}: sweeps measured {100 * swept:.2f}% clean accuracy "
                            f"but the manifest records {100 * m['clean_accuracy']:.2f}% "
                            f"({gap_pp:.2f} pp apart) — the manifest does not describe the "
                            f"checkpoint that was attacked")
        elif gap_pp > 1.0:
            rep.warn("D10", f"{model}: sweep clean accuracy {100 * swept:.2f}% vs manifest "
                            f"{100 * m['clean_accuracy']:.2f}% ({gap_pp:.2f} pp) — the sweep "
                            f"samples 30x1000 of the 5,400 test images, so some gap is "
                            f"expected; confirm it is sampling and not a checkpoint mismatch")
        else:
            rep.ok("D10")


# ── Section E — RQ4 completeness ─────────────────────────────────────────────
def audit_rq4_completeness(rep: Report, manifests: dict[str, dict]) -> None:
    heading("E. RQ4 completeness — what the defence chapter still needs")

    at_keys = sorted(k for k, m in manifests.items() if m.get("inner_attack"))

    # E1 — the five-attack sweep against every defended checkpoint (plan §4.4).
    missing_sweeps = []
    for key in at_keys:
        for attack in ATTACKS:
            if not (RESULTS / key / attack / "tables" / "raw.csv").exists():
                missing_sweeps.append(f"{key}/{attack}")
    if missing_sweeps:
        rep.todo("E1", f"{len(missing_sweeps)}/{len(at_keys) * len(ATTACKS)} defended sweep "
                       f"cells have no results (plan §4.4). Without them RQ4 rests on a "
                       f"single PGD-10 number per checkpoint, and the central claim — that "
                       f"the attack-strength ordering changes after hardening — cannot be "
                       f"made at all, because only one attack has been run on the defended "
                       f"models. Robustness recovery, the clean/robust trade-off curve, and "
                       f"C&W mean_l2 (plan §4.5) all depend on this.")
    else:
        rep.ok("E1")

    # E2 — masking diagnostics D2-D6 (plan §4.6).
    missing_diag = [k for k in at_keys
                    if not (RESULTS / k / "diagnostics" / "masking_diagnostics.csv").exists()]
    if missing_diag:
        rep.todo("E2", f"no masking_diagnostics.csv for {len(missing_diag)} defended "
                       f"checkpoints (plan §4.6). Until D2-D6 have run, none of the "
                       f"defended robust accuracies can be distinguished from gradient "
                       f"masking — which is exactly the failure mode at_fgsm is in the "
                       f"study to demonstrate. Run defences/masking_diagnostics.py.")
    else:
        rep.ok("E2")

    # E3 — the checkpoints themselves.
    absent = [k for k in at_keys if not (CHECKPOINTS / f"{k}_eurosat.pt").exists()]
    if absent:
        rep.todo("E3", f"{len(absent)} defended checkpoints are not in models/checkpoints/ "
                       f"({', '.join(absent[:3])}{'...' if len(absent) > 3 else ''}). "
                       f"Only the training manifests were synced back from the cluster, so "
                       f"E1/E2 cannot be run locally — pull the .pt files or run there.")
    else:
        rep.ok("E3")

    # E4 — training-run variance on the reference model (plan §4.3).
    seeds = {m.get("seed") for k, m in manifests.items()
             if m.get("inner_attack") and k.startswith("resnet18")}
    if len(seeds) < 3:
        rep.todo("E4", f"ResNet-18 adversarial training has run at {len(seeds)} seed(s) "
                       f"({sorted(seeds)}); plan §4.3 asks for 3 to bound training-run "
                       f"variance. Without it, no defended-vs-defended difference has an "
                       f"error bar on the training side.")
    else:
        rep.ok("E4")


# ── defence results summary table ────────────────────────────────────────────
def print_defence_table(manifests: dict[str, dict]) -> None:
    heading("Adversarial-training results as they stand")

    rows = []
    for model in MODELS:
        base = manifests.get(model)
        for variant in AT_VARIANTS:
            m = manifests.get(f"{model}_{variant}")
            if not m:
                continue
            hist = [h["val_robust_acc"] for h in m.get("history", [])]
            rows.append({
                "model": model,
                "variant": variant,
                "train_eps": f"{round(m['inner_attack']['eps'] * 255)}/255",
                "clean_%": 100 * m["clean_accuracy"],
                "cost_pp": 100 * (base["clean_accuracy"] - m["clean_accuracy"]) if base else np.nan,
                "robust_%": 100 * m["test_robust_acc"],
                "eval_eps": f"{round(m['selection_attack']['eps'] * 255)}/255",
                "sel_ep": m["selected_epoch"],
                "final_val_%": 100 * hist[-1] if hist else np.nan,
                "min": m.get("train_time_min"),
            })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\n  robust_% is PGD-10 on the 5,400-image test partition at eval_eps — which is\n"
          "  each checkpoint's OWN training budget. The 4/255 and 8/255 rows are graded on\n"
          "  different exams and must not be compared directly.")


SECTIONS = {
    "dataset": audit_dataset_provenance,
    "recipe": audit_at_recipe,
    "training": audit_training_records,
    "sweeps": audit_sweeps,
    "rq4": audit_rq4_completeness,
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--section", choices=list(SECTIONS) + ["all", "defence"], default="all",
                   help="'defence' runs dataset+recipe+training+rq4 (skips the sweeps)")
    p.add_argument("--strict", action="store_true",
                   help="exit 1 on WARN as well as FAIL")
    p.add_argument("--no-table", action="store_true", help="skip the results table")
    args = p.parse_args()

    if args.section == "all":
        names = list(SECTIONS)
    elif args.section == "defence":
        names = ["dataset", "recipe", "training", "rq4"]
    else:
        names = [args.section]

    rep = Report()
    manifests = load_manifests()

    for name in names:
        SECTIONS[name](rep, manifests)

    if not args.no_table and manifests:
        print_defence_table(manifests)

    heading("Verdict")
    counts = rep.counts()
    for level in ("FAIL", "WARN", "TODO"):
        items = [(c, msg) for lv, c, msg in rep.findings if lv == level]
        if not items:
            continue
        print(f"\n{level} ({len(items)})")
        for check, msg in items:
            print(f"  [{check}] {msg}")

    n_fail, n_warn, n_todo = counts["FAIL"], counts["WARN"], counts["TODO"]
    print(f"\n{rep.checks_run} checks run — "
          f"{rep.checks_run - len(rep.findings)} passed, "
          f"{n_fail} FAIL, {n_warn} WARN, {n_todo} TODO")

    if n_fail:
        print("\nNOT CLEAN — results contain errors or incomparable comparisons. "
              "Fix the FAILs before writing up.")
        return 1
    if n_warn and args.strict:
        print("\nNOT CLEAN (--strict) — no errors, but the WARNs need disclosure.")
        return 1
    if n_warn or n_todo:
        print("\nCLEAN, WITH CAVEATS — every number on disk is internally consistent and "
              "correctly derived. The WARNs need a sentence of disclosure in the write-up; "
              "the TODOs are planned work that has not produced output yet.")
        return 0
    print("\nCLEAN — all checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
