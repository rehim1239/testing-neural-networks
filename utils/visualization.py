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


def plot_adversarial_demo(
    x_clean: np.ndarray,
    x_adv: np.ndarray,
    y_true: np.ndarray,
    pred_clean: np.ndarray,
    conf_clean: np.ndarray,
    pred_adv: np.ndarray,
    conf_adv: np.ndarray,
    eps: float,
    class_names: list[str],
    attack_name: str = "PGD",
    attack_detail: str = "",
    save_paths: list[str | Path] | None = None,
    delta_gain: float = 20.0,
) -> None:
    """
    Explanatory figure for the background chapter: one `Clean | δ ×gain |
    Adversarial` row per example, each panel labelled with the model's
    predicted class and softmax confidence.

    Distinct from plot_adversarial_examples() above, which renders a wide grid
    of every misclassified image in a sweep subset and carries no confidences —
    that one summarises a run, this one makes the "imperceptible change, flipped
    prediction" point on two or three hand-picked examples.

    Args:
        x_clean, x_adv: (N, C, H, W) float32 [0,1], already narrowed to the
            examples to display.
        y_true:         (N,) true labels.
        pred_clean/pred_adv: (N,) predicted class indices before/after attack.
        conf_clean/conf_adv: (N,) softmax probability of the predicted class.
        eps:            ε the attack was run at (for the title/footer); pass 0
                        for budget-free attacks like C&W.
        class_names:    label-index → name, from the same list the labels are
                        indexed by (utils.datasets.EUROSAT_CLASSES).
        attack_detail:  extra attack settings for the footer, e.g. "40 steps".
        save_paths:     every path to write; the extension picks the format, so
                        passing [".png", ".pdf"] variants writes both from one
                        render. None shows the figure instead.
        delta_gain:     amplification applied to the perturbation panel. The
                        default ×20 is set for ε=2/255, where the raw δ is
                        invisible; the panel's own label always states the true
                        unamplified L∞.

    The panels keep their axes on (ticks removed) rather than calling
    axis("off"), so set_title/set_xlabel/set_ylabel actually render — an
    axis("off") axes silently drops all three.
    """
    n = len(x_clean)
    headers = ["Clean", f"Perturbation (δ ×{delta_gain:g})", "Adversarial"]

    fig, axes = plt.subplots(n, 3, figsize=(6.4, 2.55 * n + 0.75), squeeze=False)

    for row in range(n):
        clean = np.clip(x_clean[row].transpose(1, 2, 0), 0, 1)
        adv   = np.clip(x_adv[row].transpose(1, 2, 0), 0, 1)
        delta = x_adv[row] - x_clean[row]
        # Amplify around mid-grey so both signs of the perturbation are visible.
        delta_img = np.clip(delta.transpose(1, 2, 0) * delta_gain + 0.5, 0, 1)

        linf = float(np.abs(delta).max())

        panels = [
            (clean,     f"{class_names[pred_clean[row]]}  ({conf_clean[row]:.1%})", "black"),
            (delta_img, f"‖δ‖∞ = {linf * 255:.2f}/255",                             "dimgray"),
            (adv,       f"→ {class_names[pred_adv[row]]}  ({conf_adv[row]:.1%})",   "firebrick"),
        ]

        for col, (img, label, colour) in enumerate(panels):
            ax = axes[row][col]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("0.7")
                spine.set_linewidth(0.6)

            if row == 0:
                ax.set_title(headers[col], fontsize=9, fontweight="bold", pad=7)
            ax.set_xlabel(label, fontsize=8.5, color=colour, labelpad=5)
            if col == 0:
                ax.set_ylabel(f"true: {class_names[y_true[row]]}", fontsize=8.5)

    eps_label = f"ε = {round(eps * 255)}/255 (L∞)" if eps else "no ε budget (L2-minimising)"
    fig.suptitle(
        f"{attack_name} at {eps_label}: the perturbation is imperceptible, the prediction is not",
        fontsize=10.5, y=0.995,
    )

    # Footer states what the eye can't check: the true perturbation size, and
    # that every example shown was classified correctly before the attack.
    delta_all = x_adv - x_clean
    max_linf = float(np.abs(delta_all).max())
    mean_l2  = float(np.sqrt((delta_all.reshape(n, -1) ** 2).sum(axis=1)).mean())
    n_correct_clean = int((y_true == pred_clean).sum())
    n_correct_adv   = int((y_true == pred_adv).sum())
    detail = f"{attack_name} ({attack_detail})" if attack_detail else attack_name
    fig.text(
        0.5, 0.012,
        f"{detail}   •   max‖δ‖∞ = {max_linf * 255:.2f}/255   •   mean‖δ‖₂ = {mean_l2:.3f}   •   "
        f"accuracy on these examples: {n_correct_clean}/{n} → {n_correct_adv}/{n}",
        ha="center", fontsize=8, color="0.3",
    )

    fig.tight_layout(rect=(0, 0.035, 1, 0.98))

    if save_paths:
        for path in save_paths:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=300, bbox_inches="tight")
            print(f"  [plot] saved -> {path}")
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
