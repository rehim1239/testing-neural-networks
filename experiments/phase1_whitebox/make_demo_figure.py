"""
Background-chapter demonstration figure — an imperceptible perturbation that
flips the prediction.

This is not an experiment: it produces no protocol metrics and nothing here
feeds a results table. It runs one attack over a small pool of EuroSAT test
images and renders the two (or three) clearest `Clean | δ | Adversarial`
examples, each labelled with the model's predicted class and softmax
confidence, for use as an explanatory figure.

The headline numbers for the same attack come from run_eurosat.py's repeated
sub-sampling protocol (30 subsets x 1000 images, results/<model>/pgd/tables/).
The examples shown here are *selected* — the first images in a seeded pool that
were classified correctly and then flipped — so this figure illustrates the
phenomenon, it does not measure it. The selected pool indices are logged and
written to the sidecar CSV so any figure can be reproduced exactly.

Usage
-----
    python experiments/phase1_whitebox/make_demo_figure.py
    python experiments/phase1_whitebox/make_demo_figure.py --eps 0.01569   # 4/255
    python experiments/phase1_whitebox/make_demo_figure.py --attack fgsm --pool_size 64
    python experiments/phase1_whitebox/make_demo_figure.py --model vgg16_bn --variant at_pgd
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

# ── repo root on sys.path ────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

# The log lines below quote perturbation norms with the same symbols the figure
# uses. On a Windows console that defaults to cp1252 those raise
# UnicodeEncodeError and take the whole run down after the attack has already
# finished — degrade to '?' instead. No-op on Stanage, where stdio is UTF-8.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

from attacks.white_box.cw import CWL2Attack
from attacks.white_box.fgsm import FGSMAttack, build_art_classifier
from attacks.white_box.ifgsm import IFGSMAttack
from attacks.white_box.pgd import PGDAttack
from models.model_loader import load_eurosat_model
from utils.datasets import classes_from_loader, get_eurosat_loaders, loader_to_numpy
from utils.repeated_sampling import make_repeated_subsets
from utils.visualization import EUROSAT_CLASSES, plot_adversarial_demo

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("demo_figure")

# Same attack classes the phase-1 sweep uses, with the display name and the
# extra constructor kwargs each one needs beyond (classifier, eps, batch_size).
ATTACK_REGISTRY: dict[str, dict] = {
    "pgd": {
        "display": "PGD",
        "cls":     PGDAttack,
        "kwargs":  lambda cfg, args: {
            "max_iter": args.max_iter if args.max_iter is not None else cfg["max_iter"],
            "eps_step": args.eps_step if args.eps_step is not None else cfg.get("eps_step"),
        },
        "detail":  lambda cfg, args: f"{args.max_iter or cfg['max_iter']} steps",
    },
    "fgsm": {
        "display": "FGSM",
        "cls":     FGSMAttack,
        "kwargs":  lambda cfg, args: {},
        "detail":  lambda cfg, args: "single step",
    },
    "ifgsm": {
        "display": "I-FGSM",
        "cls":     IFGSMAttack,
        "kwargs":  lambda cfg, args: {
            "max_iter": args.max_iter if args.max_iter is not None else cfg["max_iter"],
        },
        "detail":  lambda cfg, args: f"{args.max_iter or cfg['max_iter']} steps",
    },
    "cw": {
        "display": "C&W (L2)",
        "cls":     CWL2Attack,
        "kwargs":  lambda cfg, args: {
            "confidence":          cfg.get("confidence", 0.0),
            "max_iter":            args.max_iter if args.max_iter is not None else cfg["max_iter"],
            "learning_rate":       cfg["learning_rate"],
            "binary_search_steps": cfg.get("binary_search_steps", 9),
            "initial_const":       cfg.get("initial_const", 0.01),
        },
        "detail":  lambda cfg, args: f"{cfg.get('binary_search_steps', 9)}x{args.max_iter or cfg['max_iter']} iters",
    },
}


# Display names for the caption — the figure itself is deliberately unlabelled
# (it sits under a \caption; see plot_adversarial_demo).
PRETTY_MODEL = {
    "resnet18":     "ResNet-18",
    "vgg16_bn":     "VGG-16 (BN)",
    "mobilenet_v2": "MobileNetV2",
}

# EuroSAT is derived from Sentinel-2, whose licence requires this acknowledgement
# wherever the imagery is reproduced. https://sentinels.copernicus.eu/documents
COPERNICUS_ATTRIBUTION = "Contains modified Copernicus Sentinel data (EuroSAT; Helber et al., 2019)."


def build_caption(rows: list[dict], args, display: str, detail: str, pool_size: int) -> str:
    """
    LaTeX \\caption for the figure, carrying everything deliberately kept off the
    figure itself: which network, the attack settings, how the examples were
    chosen, and the Copernicus attribution.
    """
    model = PRETTY_MODEL.get(args.model, args.model)
    variant = f", adversarially trained ({args.variant})" if args.variant else ""
    budget = (
        "with no $\\epsilon$ budget (minimising $L_2$)" if args.attack == "cw"
        else f"at $\\epsilon = {rows[0]['eps_over_255']}/255$ ($L_\\infty$)"
    )
    flips = "; ".join(
        f"\\textit{{{r['true_class']}}} ({r['clean_conf']:.1%}) $\\rightarrow$ "
        f"\\textit{{{r['adv_pred']}}} ({r['adv_conf']:.1%})".replace("%", "\\%")
        for r in rows
    )
    max_linf = max(r["linf_over_255"] for r in rows)

    return (
        f"Adversarial examples against {model}{variant} fine-tuned on EuroSAT, generated with "
        f"{display} ({detail}) {budget}. "
        f"Left: the unmodified image and the model's prediction. "
        f"Centre: the perturbation $\\delta$, amplified $\\times{args.delta_gain:g}$ about mid-grey "
        f"(a literal $\\delta \\times {args.delta_gain:g} + 0.5$, not per-channel normalised). "
        f"Right: the perturbed image and the model's new prediction. "
        f"The change to the image is imperceptible; the change to the prediction is not "
        f"({flips}). "
        f"The perturbation never exceeds ${max_linf:.2f}/255$ per pixel. "
        f"Both examples are drawn from a seeded pool of {pool_size} held-out test images, "
        f"selected as representative cases that were classified correctly before the attack and "
        f"incorrectly after it; aggregate success rates over the full protocol are reported in "
        f"Chapter~\\ref{{ch:results}}. "
        f"{COPERNICUS_ATTRIBUTION}"
    )


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax over raw model outputs (max-subtracted for stability)."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Render a background-chapter figure: imperceptible perturbation, flipped class"
    )
    p.add_argument("--config",      type=str, default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--model",       type=str, default="resnet18", help="resnet18 / vgg16_bn / mobilenet_v2")
    p.add_argument("--variant",     type=str, default=None,
                   help="Defence-variant suffix (e.g. at_pgd) selecting a hardened checkpoint")
    p.add_argument("--attack",      type=str, default="pgd", choices=list(ATTACK_REGISTRY))
    p.add_argument("--eps",         type=float, default=0.00784,
                   help="Perturbation budget in [0,1] pixel space (default 2/255 - the smallest "
                        "budget in the phase-1 sweep, and the most convincingly imperceptible). "
                        "Ignored by C&W, which has no eps budget.")
    p.add_argument("--max_iter",    type=int, default=None, help="Override the attack's config max_iter")
    p.add_argument("--eps_step",    type=float, default=None, help="Override config attacks.pgd.eps_step")
    p.add_argument("--pool_size",   type=int, default=32,
                   help="Candidate images attacked before picking the ones to display. Raise it if "
                        "too few images flip at a small eps.")
    p.add_argument("--n_examples",  type=int, default=2, help="Examples (rows) in the figure")
    p.add_argument("--seed",        type=int, default=None, help="Override config seed (changes which images are drawn)")
    p.add_argument("--device",      type=str, default="auto")
    p.add_argument("--delta_gain",  type=float, default=20.0,
                   help="Amplification of the perturbation panel; the panel labels always state the true Linf")
    p.add_argument("--out_dir",     type=str, default=None,
                   help="Default: <results_dir>/figures")
    p.add_argument("--out_prefix",  type=str, default=None,
                   help="Output filename stem (default: background_<attack>_demo_eps<NN>)")
    p.add_argument("--title",       type=str, default=None,
                   help="Optional title drawn on the figure. Omit for the thesis (the generated "
                        ".caption.tex carries the context instead); set it for slide decks, where "
                        "there is no caption to carry it.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = args.seed if args.seed is not None else cfg["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    spec       = ATTACK_REGISTRY[args.attack]
    attack_cfg = cfg["attacks"][args.attack]
    ds_cfg     = cfg["datasets"]["eurosat"]

    log.info("=" * 62)
    log.info(f"Demonstration figure — {spec['display']} x {args.model}"
             f"{f' [{args.variant}]' if args.variant else ''} x EuroSAT")
    log.info(f"  device:      {device}")
    log.info(f"  eps:         {args.eps} ({round(args.eps * 255)}/255)"
             + ("  (ignored — C&W has no ε budget)" if args.attack == "cw" else ""))
    log.info(f"  pool size:   {args.pool_size}   examples shown: {args.n_examples}")
    log.info(f"  seed:        {seed}")
    log.info("=" * 62)

    # ── data ────────────────────────────────────────────────────────────────
    # download=False: compute nodes have no internet, and the dataset is
    # pre-populated (see slurm/demo_figure.slurm). verify=True still catches a
    # truncated copy, which would renumber every class index.
    log.info("Loading EuroSAT test split …")
    _, test_loader = get_eurosat_loaders(
        data_dir=str(REPO_ROOT / cfg["paths"]["data_dir"]),
        batch_size=cfg["phase1"]["batch_size"],
        test_fraction=cfg["finetune"]["eurosat"]["test_fraction"],
        num_samples=None,
        seed=cfg["seed"],          # the split itself always uses the master seed
    )
    x_pool, y_pool = loader_to_numpy(test_loader)
    dataset_classes = classes_from_loader(test_loader)
    log.info(f"  Test pool: {x_pool.shape[0]} images")

    # One subset drawn by the same seeded machinery the protocol uses, so the
    # candidates are traceable rather than ad hoc.
    subset = make_repeated_subsets(
        x_pool, y_pool, subset_size=args.pool_size, n_repeats=1, master_seed=seed,
    )[0]
    x, y, pool_indices = subset["x"], subset["y"], subset["indices"]
    log.info(f"  Candidate pool: {len(x)} images (subset seed {subset['seed']})")

    # ── model ───────────────────────────────────────────────────────────────
    model = load_eurosat_model(
        args.model,
        REPO_ROOT / cfg["paths"]["checkpoint_dir"],
        device,
        expected_classes=dataset_classes,
        variant=args.variant,
    )
    classifier = build_art_classifier(
        model=model,
        mean=tuple(ds_cfg["mean"]),
        std=tuple(ds_cfg["std"]),
        input_shape=(3, ds_cfg["image_size"], ds_cfg["image_size"]),
        num_classes=ds_cfg["num_classes"],
        device=device,
    )

    # ── clean predictions ───────────────────────────────────────────────────
    probs_clean = softmax(classifier.predict(x))
    pred_clean  = probs_clean.argmax(axis=1)
    conf_clean  = probs_clean[np.arange(len(x)), pred_clean]
    clean_acc   = float((pred_clean == y).mean())
    log.info(f"  Clean accuracy over the pool: {clean_acc * 100:.1f}%")
    if clean_acc < 0.5:
        # Not the protocol's clean-accuracy gate (the pool is far too small for
        # that), just a loud hint that something is wrong before a figure of
        # nonsense gets written.
        log.warning(
            "  Clean accuracy is implausibly low for a fine-tuned EuroSAT checkpoint (~95%% expected). "
            "Check the dataset copy and the checkpoint's class ordering: "
            "python experiments/phase1_whitebox/verify_environment.py"
        )

    # ── attack ──────────────────────────────────────────────────────────────
    log.info(f"Running {spec['display']} on the pool …")
    attack = spec["cls"](
        classifier, eps=args.eps, batch_size=attack_cfg.get("batch_size", 32),
        **spec["kwargs"](attack_cfg, args),
    )
    x_adv = attack.generate(x)

    probs_adv = softmax(classifier.predict(x_adv))
    pred_adv  = probs_adv.argmax(axis=1)
    conf_adv  = probs_adv[np.arange(len(x)), pred_adv]

    # ── pick the examples to display ────────────────────────────────────────
    # Correct before the attack AND wrong after it — anything else fails to make
    # the point (a already-misclassified image proves nothing about the attack).
    flipped = np.where((pred_clean == y) & (pred_adv != y))[0]
    log.info(f"  {len(flipped)}/{len(x)} pool images were correct clean and flipped by the attack")
    if len(flipped) < args.n_examples:
        log.error(
            f"Only {len(flipped)} usable example(s) found, need {args.n_examples}. "
            f"Raise --pool_size (currently {args.pool_size}) or --eps (currently "
            f"{round(args.eps * 255)}/255) and re-run."
        )
        return 1
    chosen = flipped[: args.n_examples]

    # ── outputs ─────────────────────────────────────────────────────────────
    out_dir = Path(args.out_dir) if args.out_dir else REPO_ROOT / cfg["paths"]["results_dir"] / "figures"
    prefix = args.out_prefix or f"background_{args.attack}_demo_eps{round(args.eps * 255):02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for rank, idx in enumerate(chosen):
        delta = x_adv[idx] - x[idx]
        linf = float(np.abs(delta).max())
        l2   = float(np.sqrt((delta ** 2).sum()))
        rows.append({
            "example":        rank + 1,
            "model":          args.model,
            "variant":        args.variant or "baseline",
            "attack":         spec["display"],
            "eps":            args.eps,
            "eps_over_255":   round(args.eps * 255),
            "subset_seed":    subset["seed"],
            "pool_position":  int(idx),
            "test_pool_index": int(pool_indices[idx]),
            "true_class":     EUROSAT_CLASSES[y[idx]],
            "clean_pred":     EUROSAT_CLASSES[pred_clean[idx]],
            "clean_conf":     float(conf_clean[idx]),
            "adv_pred":       EUROSAT_CLASSES[pred_adv[idx]],
            "adv_conf":       float(conf_adv[idx]),
            "linf":           linf,
            "linf_over_255":  linf * 255,
            "l2":             l2,
        })
        log.info(
            f"  example {rank + 1}: test index {pool_indices[idx]}  "
            f"{EUROSAT_CLASSES[y[idx]]} ({conf_clean[idx]:.1%}) -> "
            f"{EUROSAT_CLASSES[pred_adv[idx]]} ({conf_adv[idx]:.1%})  "
            f"‖δ‖∞={linf * 255:.2f}/255  ‖δ‖₂={l2:.3f}"
        )

    csv_path = out_dir / f"{prefix}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    log.info(f"  Per-example numbers saved -> {csv_path}")

    # The caption carries the model, attack settings, selection provenance and
    # the Copernicus attribution — none of which are drawn on the figure, since
    # a suptitle above a \caption duplicates it. Written as a sidecar so it can
    # be \input directly and never drifts from the numbers in the figure.
    caption = build_caption(rows, args, spec["display"], spec["detail"](attack_cfg, args), args.pool_size)
    caption_path = out_dir / f"{prefix}.caption.tex"
    caption_path.write_text(f"\\caption{{{caption}}}\n", encoding="utf-8")
    log.info(f"  LaTeX caption saved -> {caption_path}")

    plot_adversarial_demo(
        x_clean=x[chosen],
        x_adv=x_adv[chosen],
        y_true=y[chosen],
        pred_clean=pred_clean[chosen],
        conf_clean=conf_clean[chosen],
        pred_adv=pred_adv[chosen],
        conf_adv=conf_adv[chosen],
        eps=0.0 if args.attack == "cw" else args.eps,
        class_names=EUROSAT_CLASSES,
        attack_name=spec["display"],
        attack_detail=spec["detail"](attack_cfg, args),
        save_paths=[out_dir / f"{prefix}.png", out_dir / f"{prefix}.pdf"],
        delta_gain=args.delta_gain,
        title=args.title,
    )

    log.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
