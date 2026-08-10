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
    title: str | None = None,
    panel_size: float = 1.7,
) -> None:
    """
    Explanatory figure for the background chapter: one `Clean | δ ×gain |
    Adversarial` row per example, each panel labelled with the model's
    predicted class and softmax confidence.

    Distinct from plot_adversarial_examples() above, which renders a wide grid
    of every misclassified image in a sweep subset and carries no confidences —
    that one summarises a run, this one makes the "imperceptible change, flipped
    prediction" point on two or three hand-picked examples.

    Intended to sit under a LaTeX \\caption, so it carries no title by default:
    the model, dataset, attack settings and Copernicus attribution belong in the
    caption, and repeating them above the figure reads as duplication in a
    thesis. `title` is there for slide decks, where nothing else supplies context.

    Args:
        x_clean, x_adv: (N, C, H, W) float32 [0,1], already narrowed to the
            examples to display.
        y_true:         (N,) true labels.
        pred_clean/pred_adv: (N,) predicted class indices before/after attack.
        conf_clean/conf_adv: (N,) softmax probability of the predicted class.
        eps:            ε the attack was run at (for the footer); pass 0 for
                        budget-free attacks like C&W.
        class_names:    label-index → name, from the same list the labels are
                        indexed by (utils.datasets.EUROSAT_CLASSES).
        attack_detail:  extra attack settings for the footer, e.g. "40 steps".
        save_paths:     every path to write; the extension picks the format, so
                        passing [".png", ".pdf"] variants writes both from one
                        render. None shows the figure instead.
        delta_gain:     amplification applied to the perturbation panel — a
                        literal `δ * gain + 0.5`, no per-channel normalisation,
                        which is what lets the header state the exact factor.
                        At ε=2/255 the panel spans [0.343, 0.657]: mid-tones,
                        not saturated colour. It nonetheless *looks* vivid,
                        because a sign-based attack drives every channel to one
                        of two values, so the panel holds just 8 discrete
                        colours dithered per-pixel. Lower the gain (or display
                        |δ| in greyscale) if that reads as overstating the
                        perturbation; the header text follows the value.
        title:          optional figure title. Leave None for LaTeX.
        panel_size:     side length of each image panel, in inches.

    Panels are placed with explicit `add_axes` geometry rather than
    `subplots` + `tight_layout`, so every cell is exactly square. imshow forces
    aspect="equal", so a non-square axes box letterboxes the image and leaves
    dead space *inside* the axes that bbox_inches="tight" cannot reach — it only
    trims the figure's outer margin.

    The panels also keep their axes on (ticks removed) rather than calling
    axis("off"), so set_title/set_xlabel/set_ylabel actually render — an
    axis("off") axes silently drops all three.
    """
    n = len(x_clean)
    headers = ["Clean", f"Perturbation (δ ×{delta_gain:g})", "Adversarial"]

    # ── explicit geometry, in inches ─────────────────────────────────────────
    P          = panel_size
    left       = 0.62          # "true: <class>" row label
    right      = 0.06
    top        = 0.30 + (0.30 if title else 0.0)   # column headers (+ title)
    label_strip = 0.30         # per-panel caption under each row
    col_gap    = 0.09          # without this the three panels read as one strip
    row_gap    = 0.10
    bottom     = 0.30          # footer line

    fig_w = left + 3 * P + 2 * col_gap + right
    fig_h = top + n * (P + label_strip) + (n - 1) * row_gap + bottom
    fig = plt.figure(figsize=(fig_w, fig_h))

    for row in range(n):
        clean = np.clip(x_clean[row].transpose(1, 2, 0), 0, 1)
        adv   = np.clip(x_adv[row].transpose(1, 2, 0), 0, 1)
        delta = x_adv[row] - x_clean[row]
        # Amplify around mid-grey so both signs of the perturbation are visible.
        delta_img = np.clip(delta.transpose(1, 2, 0) * delta_gain + 0.5, 0, 1)

        linf = float(np.abs(delta).max())
        correct_clean = y_true[row] == pred_clean[row]
        correct_adv   = y_true[row] == pred_adv[row]

        # ✓/✗ carry the correct-vs-wrong distinction independently of colour, so
        # the figure survives greyscale printing and colour-blind readers; the
        # red and the bold weight are the third and fourth redundant cues.
        panels = [
            (clean,
             f"{'✓' if correct_clean else '✗'} {class_names[pred_clean[row]]}  ({conf_clean[row]:.1%})",
             "black" if correct_clean else "firebrick",
             "normal" if correct_clean else "bold"),
            (delta_img, f"‖δ‖∞ = {linf * 255:.2f}/255", "dimgray", "normal"),
            (adv,
             f"{'✓' if correct_adv else '✗'} {class_names[pred_adv[row]]}  ({conf_adv[row]:.1%})",
             "black" if correct_adv else "firebrick",
             "normal" if correct_adv else "bold"),
        ]

        panel_top = fig_h - top - row * (P + label_strip + row_gap)

        for col, (img, label, colour, weight) in enumerate(panels):
            ax = fig.add_axes((
                (left + col * (P + col_gap)) / fig_w,
                (panel_top - P) / fig_h,
                P / fig_w,
                P / fig_h,
            ))
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("0.7")
                spine.set_linewidth(0.6)

            if row == 0:
                ax.set_title(headers[col], fontsize=9, fontweight="bold", pad=6)
            ax.set_xlabel(label, fontsize=8.5, color=colour, fontweight=weight, labelpad=4)
            if col == 0:
                ax.set_ylabel(f"true:\n{class_names[y_true[row]]}", fontsize=8, labelpad=3)

    if title:
        fig.suptitle(title, fontsize=10.5, y=1 - 0.06 / fig_h)

    # Footer states the one thing the eye can't check — that these were correct
    # before the attack. Kept short deliberately: a line wider than the panels
    # makes bbox_inches="tight" widen the whole figure, which then shrinks the
    # panels once LaTeX scales it to \textwidth. The per-image ‖δ‖∞ is already
    # under each perturbation panel and the L2 norms are in the sidecar CSV, so
    # repeating them here would cost panel size for nothing.
    n_correct_clean = int((y_true == pred_clean).sum())
    n_correct_adv   = int((y_true == pred_adv).sum())
    detail = f"{attack_name} ({attack_detail})" if attack_detail else attack_name
    eps_label = f"ε = {round(eps * 255)}/255 (L∞)" if eps else "no ε budget (L2-minimising)"
    fig.text(
        0.5, 0.10 / fig_h,
        f"{detail}, {eps_label}   •   correct before the attack: "
        f"{n_correct_clean}/{n}   •   after: {n_correct_adv}/{n}",
        ha="center", fontsize=7.5, color="0.3",
    )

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
