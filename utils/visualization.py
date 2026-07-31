"""
utils/visualization.py
-----------------------
Plotting helpers for adversarial robustness results.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# EuroSAT class names for image grids, re-exported from utils.datasets, which
# owns the canonical ordering and checks the on-disk dataset against it — the
# names shown on a figure must come from the same list the labels are indexed
# by, or the grids quietly mislabel every tile.
from utils.datasets import EUROSAT_CLASSES  # noqa: F401  (re-export)

# CIFAR-10 class names for image grids
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def _errbar_from_ci(df: pd.DataFrame, mean_col: str, scale: float = 1.0) -> np.ndarray | None:
    """
    Build a (2, N) yerr array (in percent, if scale=100) from
    `{mean_col}`_ci_low/_ci_high columns, or None if the DataFrame doesn't
    carry CI columns (single-run data).
    """
    lo_col, hi_col = f"{mean_col}_ci_low", f"{mean_col}_ci_high"
    if lo_col not in df.columns or hi_col not in df.columns:
        return None
    mean = df[mean_col]
    return np.vstack([mean - df[lo_col], df[hi_col] - mean]) * scale


def plot_accuracy_vs_eps(
    df: pd.DataFrame,
    title: str = "FGSM: Accuracy vs ε",
    save_path: str | Path | None = None,
) -> None:
    """
    Plot accuracy / ASR vs ε. Accepts either single-run columns
    (clean_acc, adv_acc, asr) or repeated-subsample summary columns
    (clean_acc_mean, adv_acc_mean, asr_mean, plus *_ci_low/_ci_high), in
    which case the mean is plotted with a 95% CI error bar (design §4.1).
    """
    has_ci = "clean_acc_mean" in df.columns
    clean_col = "clean_acc_mean" if has_ci else "clean_acc"
    adv_col   = "adv_acc_mean"   if has_ci else "adv_acc"
    asr_col   = "asr_mean"       if has_ci else "asr"

    fig, ax1 = plt.subplots(figsize=(7, 4))

    eps_labels = df["eps_over_255"].astype(str) + "/255"

    ax1.errorbar(
        eps_labels, df[clean_col] * 100,
        yerr=_errbar_from_ci(df, clean_col, scale=100),
        fmt="k--", label="Clean accuracy", linewidth=1.5, capsize=3,
    )
    ax1.errorbar(
        eps_labels, df[adv_col] * 100,
        yerr=_errbar_from_ci(df, adv_col, scale=100),
        fmt="b-o", label="Adversarial accuracy", linewidth=1.5, capsize=3,
    )
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Perturbation budget ε")

    ax2 = ax1.twinx()
    ax2.errorbar(
        eps_labels, df[asr_col] * 100,
        yerr=_errbar_from_ci(df, asr_col, scale=100),
        fmt="r-s", label="ASR (%)", linewidth=1.5, alpha=0.7, capsize=3,
    )
    ax2.set_ylabel("Attack Success Rate (%)", color="r")
    ax2.tick_params(axis="y", labelcolor="r")
    ax2.set_ylim(0, 105)

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left")

    ax1.set_title(title)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [plot] saved -> {save_path}")
    else:
        plt.show()
    plt.close(fig)


def plot_adversarial_examples(
    x_clean: np.ndarray,
    x_adv: np.ndarray,
    y_true: np.ndarray,
    y_pred_adv: np.ndarray,
    eps: float,
    n_cols: int = 8,
    class_names: list[str] | None = None,
    save_path: str | Path | None = None,
    attack_name: str = "FGSM",
) -> None:
    """
    Grid showing clean image / adversarial image / perturbation (×10) triplets
    for the first n_cols misclassified examples.

    Args:
        x_clean:    (N, C, H, W) float32 [0,1] clean images.
        x_adv:      (N, C, H, W) float32 [0,1] adversarial images.
        y_true:     (N,) true labels.
        y_pred_adv: (N,) model predictions on adversarial images.
        eps:        ε value (for title).
        n_cols:     Number of examples to show.
        class_names: Optional list of class name strings.
        save_path:  Save path or None to show interactively.
        attack_name: Name of the attack, used in the figure title.
    """
    if class_names is None:
        class_names = [str(i) for i in range(max(y_true) + 1)]

    # Select misclassified examples
    misclassified = np.where(y_true != y_pred_adv)[0]
    indices = misclassified[:n_cols]

    if len(indices) == 0:
        print("  [plot] No misclassified examples to display.")
        return

    n_cols = len(indices)
    fig, axes = plt.subplots(3, n_cols, figsize=(n_cols * 1.5, 5))

    for col, idx in enumerate(indices):
        clean = np.clip(x_clean[idx].transpose(1, 2, 0), 0, 1)
        adv   = np.clip(x_adv[idx].transpose(1, 2, 0), 0, 1)
        diff  = np.clip((adv - clean) * 10 + 0.5, 0, 1)  # amplify ×10, centre at 0.5

        for row, (img, label) in enumerate(
            zip([clean, adv, diff], ["Clean", "Adversarial", "Δ ×10"])
        ):
            ax = axes[row, col] if n_cols > 1 else axes[row]
            ax.imshow(img)
            ax.axis("off")
            if row == 0:
                ax.set_title(class_names[y_true[idx]], fontsize=7)
            if row == 1:
                ax.set_title(f"→{class_names[y_pred_adv[idx]]}", fontsize=7, color="red")
            if col == 0:
                ax.set_ylabel(label, fontsize=8)

    fig.suptitle(f"{attack_name} ε={eps:.4f} ({round(eps*255)}/255) — misclassified examples", fontsize=9)
    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  [plot] saved -> {save_path}")
    else:
        plt.show()
    plt.close(fig)
