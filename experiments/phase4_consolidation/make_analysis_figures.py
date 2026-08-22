"""
experiments/phase4_consolidation/make_analysis_figures.py
---------------------------------------------------------
Generates the analysis figures referenced by reports/01–03 from the summary.csv
and raw.csv files in the result tree. Companion to make_results_tables.py, whose
loader and naming constants it reuses — nothing is transcribed by hand, so the
figures follow the data the same way the master tables do.

Covers the nine eps4 cells only. The eps8 checkpoints and the Phase-0 CIFAR-10
pilot are deliberately out of scope for the reports.

Usage
-----
    python experiments/phase4_consolidation/make_analysis_figures.py
    python experiments/phase4_consolidation/make_analysis_figures.py --out-dir reports/figures
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from make_results_tables import ATTACKS, MODEL_DISPLAY, MODELS, VARIANTS, load  # noqa: E402

# Palette: validated categorical slot order (light mode), ink/chrome from the
# same reference palette. Colors follow the entity: an attack or a variant keeps
# its color in every figure it appears in.
ATTACK_COLOR = {"FGSM": "#2a78d6", "I-FGSM": "#eb6834", "PGD": "#1baf7a",
                "C&W": "#eda100", "JSMA": "#e87ba4"}
VARIANT_COLOR = {"Baseline": "#2a78d6", "AT-PGD": "#eb6834", "AT-FGSM": "#1baf7a"}
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"

EPS = [2, 4, 8, 16]
LINF = ["FGSM", "I-FGSM", "PGD"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11, "figure.titlesize": 13,
    "legend.frameon": False,
})


def cellv(df, model, variant, attack, eps, col):
    hit = df[(df.model == model) & (df.variant == variant)
             & (df.attack == attack) & (df.eps == eps)]
    return None if hit.empty else float(hit.iloc[0][col])


def save(fig, out_dir: Path, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png/.pdf")


def fig_asr_vs_eps(df, out_dir, variant, name, title):
    """One panel per model: ASR vs eps for the L-inf attacks; C&W / JSMA as
    budget-free reference levels (dashed)."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, m in zip(axes, MODELS):
        for a in LINF:
            ys = [cellv(df, m, variant, a, e, "asr") for e in EPS]
            ax.plot(EPS, ys, marker="o", ms=5, lw=2, color=ATTACK_COLOR[a],
                    label=a)
        for a in ("C&W", "JSMA"):
            y = cellv(df, m, variant, a, 0, "asr")
            ax.axhline(y, color=ATTACK_COLOR[a], lw=1.6, ls=(0, (4, 3)),
                       label=f"{a} (no ε)")
        ax.set_title(MODEL_DISPLAY[m], color=INK)
        ax.set_xscale("log", base=2)
        ax.set_xticks(EPS)
        ax.set_xticklabels([f"{e}/255" for e in EPS])
        ax.minorticks_off()
        ax.set_xlabel("ε (L∞ budget)")
        ax.set_ylim(0, 103)
    axes[0].set_ylabel("Attack success rate (%)")
    axes[-1].legend(loc="lower right", fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", color=INK)
    save(fig, out_dir, name)


def fig_defended_grid(df, out_dir):
    """3x3 grid — rows: models, cols: variants — ASR vs eps for the L-inf
    attacks. Shows how the curves collapse (and re-order) under defence."""
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.2), sharex=True, sharey=True)
    for i, m in enumerate(MODELS):
        for j, v in enumerate(VARIANTS):
            ax = axes[i][j]
            for a in LINF:
                ys = [cellv(df, m, v, a, e, "asr") for e in EPS]
                ax.plot(EPS, ys, marker="o", ms=4.5, lw=2,
                        color=ATTACK_COLOR[a], label=a)
            ax.set_xscale("log", base=2)
            ax.set_xticks(EPS)
            ax.set_xticklabels([f"{e}" for e in EPS])
            ax.minorticks_off()
            ax.set_ylim(0, 103)
            if i == 0:
                ax.set_title(v, color=INK)
            if i == 2:
                ax.set_xlabel("ε (/255)")
            if j == 0:
                ax.set_ylabel(f"{MODEL_DISPLAY[m]}\nASR (%)")
    axes[0][2].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("ASR vs ε before and after adversarial training (L∞ attacks)",
                 x=0.01, ha="left", color=INK)
    save(fig, out_dir, "fig2_defended_asr_vs_eps")


def fig_tradeoff(df, out_dir):
    """Clean accuracy vs robust accuracy under PGD 8/255 — the nine cells."""
    marker = {"resnet18": "o", "vgg16_bn": "s", "mobilenet_v2": "^"}
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for m in MODELS:
        for v in VARIANTS:
            x = cellv(df, m, v, "PGD", 8, "clean")
            y = cellv(df, m, v, "PGD", 8, "adv")
            ax.scatter(x, y, s=95, marker=marker[m], color=VARIANT_COLOR[v],
                       edgecolors=SURFACE, linewidths=2, zorder=3)
    # Direct labels: one per model on the baseline points (which sit on y=0),
    # staggered vertically so the three close x-positions don't collide.
    for dy, m in zip((10, 24, 38), MODELS):
        x = cellv(df, m, "Baseline", "PGD", 8, "clean")
        ax.annotate(MODEL_DISPLAY[m], (x, 0), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=8.5, color=INK2)
    handles = [plt.Line2D([], [], marker=marker[m], ls="", ms=8, color=MUTED,
                          label=MODEL_DISPLAY[m]) for m in MODELS] + \
              [plt.Line2D([], [], marker="o", ls="", ms=8,
                          color=VARIANT_COLOR[v], label=v) for v in VARIANTS]
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, ncol=2)
    ax.set_xlabel("Clean accuracy (%)")
    ax.set_ylabel("Robust accuracy under PGD 8/255 (%)")
    ax.set_title("The robustness–accuracy trade-off (nine checkpoints)",
                 loc="left", color=INK)
    ax.set_ylim(-3, None)
    save(fig, out_dir, "fig3_tradeoff_clean_vs_robust")


def fig_recovery(df, out_dir):
    """Robust-accuracy recovery (defended − baseline adv acc, pp) per attack at
    the reference budget 8/255 (C&W and JSMA carry no budget)."""
    attacks = list(ATTACKS.values())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    w = 0.36
    xs = np.arange(len(attacks))
    for ax, m in zip(axes, MODELS):
        for k, v in enumerate(("AT-PGD", "AT-FGSM")):
            gains = []
            for a in attacks:
                e = 8 if a in LINF else 0
                gains.append(cellv(df, m, v, a, e, "adv")
                             - cellv(df, m, "Baseline", a, e, "adv"))
            ax.bar(xs + (k - 0.5) * w, gains, width=w - 0.04,
                   color=VARIANT_COLOR[v], label=v, zorder=3)
        ax.set_title(MODEL_DISPLAY[m], color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels(attacks, fontsize=8.5)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Robust-accuracy gain (pp)")
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Robustness recovered by adversarial training (ε = 8/255 for "
                 "L∞ attacks; C&W/JSMA budget-free)", x=0.01, ha="left",
                 color=INK, y=1.04)
    save(fig, out_dir, "fig4_recovery_by_attack")


def fig_cw_gap(df, out_dir):
    """C&W ASR minus PGD-16/255 ASR per cell. Negative = the unbounded attack
    under-performs a bounded one it should dominate."""
    rows = [(m, v, cellv(df, m, v, "C&W", 0, "asr")
             - cellv(df, m, v, "PGD", 16, "asr"))
            for m in MODELS for v in VARIANTS]
    rows.sort(key=lambda r: r[2])
    labels = [f"{MODEL_DISPLAY[m]} — {v}" for m, v, _ in rows]
    gaps = [g for _, _, g in rows]
    colors = [VARIANT_COLOR[v] for _, v, _ in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ys = np.arange(len(rows))
    ax.barh(ys, gaps, color=colors, height=0.62, zorder=3)
    for y, g in zip(ys, gaps):
        ax.annotate(f"{g:+.1f}", (g, y), textcoords="offset points",
                    xytext=(-6, 0), ha="right", va="center", fontsize=8.5,
                    color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=9)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-58, 2)
    ax.set_xlabel("C&W ASR − PGD 16/255 ASR (pp)")
    ax.set_title("The C&W anomaly: unbounded C&W vs bounded PGD",
                 loc="left", color=INK)
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9,
                          color=VARIANT_COLOR[v], label=v) for v in VARIANTS]
    ax.legend(handles=handles, loc="upper left", fontsize=8.5)
    save(fig, out_dir, "fig5_cw_anomaly_gap")


def load_raw(results_dir: Path, attack_dir: str) -> pd.DataFrame:
    rows = []
    for m in MODELS:
        for vlabel, suffix in VARIANTS.items():
            p = results_dir / f"{m}{suffix}" / attack_dir / "tables" / "raw.csv"
            if not p.exists():
                continue
            d = pd.read_csv(p)
            d["model"], d["variant"] = m, vlabel
            rows.append(d[["model", "variant", "asr"]])
    return pd.concat(rows, ignore_index=True)


def fig_jsma_variance(results_dir, out_dir):
    """Per-subset ASR spread, C&W vs JSMA, all nine cells: JSMA's random-target
    policy adds between-subset variance no other attack carries."""
    cw, js = load_raw(results_dir, "cw"), load_raw(results_dir, "jsma")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, MODELS):
        for i, v in enumerate(VARIANTS):
            for k, (d, a) in enumerate(((cw, "C&W"), (js, "JSMA"))):
                y = d[(d.model == m) & (d.variant == v)].asr.values * 100
                x = i + (k - 0.5) * 0.36
                ax.scatter(x + rng.uniform(-0.07, 0.07, len(y)), y, s=12,
                           color=ATTACK_COLOR[a], alpha=0.55, lw=0, zorder=3)
                ax.plot([x - 0.11, x + 0.11], [np.mean(y)] * 2, color=INK,
                        lw=1.6, zorder=4)
        ax.set_title(MODEL_DISPLAY[m], color=INK)
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels(list(VARIANTS), fontsize=8.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("ASR per 1,000-image subset (%)")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=7,
                          color=ATTACK_COLOR[a], label=a) for a in ("C&W", "JSMA")]
    handles.append(plt.Line2D([], [], color=INK, lw=1.6, label="cell mean"))
    axes[-1].legend(handles=handles, loc="lower left", fontsize=8.5)
    fig.suptitle("Between-subset spread: C&W vs JSMA (n = 30 subsets per cell)",
                 x=0.01, ha="left", color=INK)
    save(fig, out_dir, "fig6_jsma_subset_variance")


def fig_throughput(results_dir, out_dir):
    """Cost of testing: baseline-cell attack throughput, log scale."""
    attacks = list(ATTACKS.items())
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharex=True)
    for ax, m in zip(axes, MODELS):
        vals = []
        for adir, alabel in attacks:
            s = pd.read_csv(results_dir / m / adir / "tables" / "summary.csv")
            vals.append(s.throughput_img_s_mean.mean())
        ys = np.arange(len(attacks))[::-1]
        ax.barh(ys, vals, color="#2a78d6", height=0.62, zorder=3)
        for y, val in zip(ys, vals):
            ax.annotate(f"{val:,.1f}" if val < 10 else f"{val:,.0f}",
                        (val, y), textcoords="offset points", xytext=(4, 0),
                        va="center", fontsize=8.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xlim(0.1, 3e4)
        ax.set_yticks(ys)
        ax.set_yticklabels([a for _, a in attacks], fontsize=9)
        ax.set_title(MODEL_DISPLAY[m], color=INK)
        ax.set_xlabel("images / s (log)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("The cost of testing: attack throughput on the undefended "
                 "checkpoints", x=0.01, ha="left", color=INK, y=1.04)
    save(fig, out_dir, "fig7_throughput")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--out-dir", type=Path, default=Path("reports/figures"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load(args.results_dir)
    df["asr"] = df["asr"].astype(float)

    fig_asr_vs_eps(df, args.out_dir, "Baseline", "fig1_baseline_asr_vs_eps",
                   "ASR vs ε on the undefended checkpoints")
    fig_defended_grid(df, args.out_dir)
    fig_tradeoff(df, args.out_dir)
    fig_recovery(df, args.out_dir)
    fig_cw_gap(df, args.out_dir)
    fig_jsma_variance(args.results_dir, args.out_dir)
    fig_throughput(args.results_dir, args.out_dir)
    print(f"done — figures in {args.out_dir}")


if __name__ == "__main__":
    main()
