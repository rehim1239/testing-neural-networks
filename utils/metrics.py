"""
utils/metrics.py
----------------
Evaluation metrics for adversarial robustness experiments.

All functions operate on numpy arrays so they work identically whether
the predictions come from ART classifiers or raw PyTorch models.
"""

from __future__ import annotations

import numpy as np


def clean_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correctly classified clean examples."""
    return float(np.mean(y_true == y_pred))


def adversarial_accuracy(y_true: np.ndarray, y_pred_adv: np.ndarray) -> float:
    """Fraction of adversarial examples that are still correctly classified."""
    return float(np.mean(y_true == y_pred_adv))


def attack_success_rate(
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_adv: np.ndarray,
) -> float:
    """
    Attack Success Rate (ASR): fraction of *originally correct* predictions
    that are flipped by the attack.

    Only considers samples that were correctly classified on clean input —
    this is the standard definition used in FGSM/PGD literature.
    """
    correctly_classified = y_true == y_pred_clean
    if correctly_classified.sum() == 0:
        return 0.0
    flipped = (y_true != y_pred_adv) & correctly_classified
    return float(flipped.sum() / correctly_classified.sum())


def linf_perturbation(
    x_clean: np.ndarray, x_adv: np.ndarray
) -> tuple[float, float]:
    """
    L∞ perturbation statistics over the batch.

    Returns:
        (mean_linf, max_linf) — per-image L∞ norms.
    """
    diff = np.abs(x_adv - x_clean)
    # L∞ per image: max over C, H, W
    per_image_linf = diff.reshape(len(diff), -1).max(axis=1)
    return float(per_image_linf.mean()), float(per_image_linf.max())


def l2_perturbation(
    x_clean: np.ndarray, x_adv: np.ndarray
) -> tuple[float, float]:
    """
    L2 perturbation statistics over the batch — the norm C&W optimises
    directly (unlike FGSM/I-FGSM/PGD, which are L∞-bounded).

    Returns:
        (mean_l2, max_l2) — per-image L2 norms.
    """
    diff = x_adv - x_clean
    # L2 per image: sqrt(sum of squares) over C, H, W
    per_image_l2 = np.sqrt((diff.reshape(len(diff), -1) ** 2).sum(axis=1))
    return float(per_image_l2.mean()), float(per_image_l2.max())


def success_mask(
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_adv: np.ndarray,
) -> np.ndarray:
    """
    Images the attack actually had to work for: correct before, wrong after.

    This is the population a *minimum-norm* attack's perturbation size should be
    averaged over, and it is the convention Carlini & Wagner report under. The
    two excluded groups would both bias the mean, in opposite directions:

      * originally misclassified — the attack objective is already satisfied, so
        a minimum-norm attack returns them near-unperturbed and they drag the
        mean toward zero. On a defended model that is ~30% of the batch.
      * attacked but unsuccessful — the search ran out of budget, so the
        perturbation recorded is wherever it stopped, not a distance to a
        decision boundary it never reached.

    For ε-bounded attacks (FGSM/I-FGSM/PGD) the perturbation is pinned at ε for
    every image regardless, so restricting the population barely moves the mean
    — the `_success` columns exist for C&W and JSMA.
    """
    return (y_true == y_pred_clean) & (y_true != y_pred_adv)


def summarise_attack(
    eps: float,
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_adv: np.ndarray,
    x_clean: np.ndarray,
    x_adv: np.ndarray,
    elapsed_sec: float,
) -> dict:
    """
    Aggregate all metrics for one (attack, ε) combination into a single dict.
    Suitable for collecting into a pandas DataFrame row.

    Perturbation size is reported twice: over the whole batch (`mean_l2`, …) and
    over successfully-attacked, originally-correct images only (`mean_l2_success`,
    …). Quote the `_success` columns for the minimum-norm attacks — see
    `success_mask` for why the unrestricted ones mislead there.
    """
    mean_linf, max_linf = linf_perturbation(x_clean, x_adv)
    mean_l2, max_l2 = l2_perturbation(x_clean, x_adv)

    hit = success_mask(y_true, y_pred_clean, y_pred_adv)
    if hit.any():
        mean_linf_s, max_linf_s = linf_perturbation(x_clean[hit], x_adv[hit])
        mean_l2_s, max_l2_s = l2_perturbation(x_clean[hit], x_adv[hit])
    else:
        mean_linf_s = max_linf_s = mean_l2_s = max_l2_s = float("nan")

    return {
        "eps":               eps,
        "eps_over_255":      round(eps * 255),
        "clean_acc":         clean_accuracy(y_true, y_pred_clean),
        "adv_acc":           adversarial_accuracy(y_true, y_pred_adv),
        "asr":               attack_success_rate(y_true, y_pred_clean, y_pred_adv),
        "mean_linf":         mean_linf,
        "max_linf":          max_linf,
        "mean_l2":           mean_l2,
        "max_l2":            max_l2,
        "mean_linf_success": mean_linf_s,
        "max_linf_success":  max_linf_s,
        "mean_l2_success":   mean_l2_s,
        "max_l2_success":    max_l2_s,
        "n_success":         int(hit.sum()),
        "n_samples":         len(y_true),
        "elapsed_sec":       round(elapsed_sec, 2),
        "throughput_img_s":  round(len(y_true) / elapsed_sec, 1),
    }
