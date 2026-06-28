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
    """
    mean_linf, max_linf = linf_perturbation(x_clean, x_adv)
    return {
        "eps":               eps,
        "eps_over_255":      round(eps * 255),
        "clean_acc":         clean_accuracy(y_true, y_pred_clean),
        "adv_acc":           adversarial_accuracy(y_true, y_pred_adv),
        "asr":               attack_success_rate(y_true, y_pred_clean, y_pred_adv),
        "mean_linf":         mean_linf,
        "max_linf":          max_linf,
        "n_samples":         len(y_true),
        "elapsed_sec":       round(elapsed_sec, 2),
        "throughput_img_s":  round(len(y_true) / elapsed_sec, 1),
    }
