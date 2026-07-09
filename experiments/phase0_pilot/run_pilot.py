"""
Usage
-----
    python experiments/phase0_pilot/run_pilot.py
    python experiments/phase0_pilot/run_pilot.py --num_samples 2000 --batch_size 64
"""

from __future__ import annotations

import argparse
import logging
import os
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

from attacks.white_box.fgsm import FGSMAttack, build_art_classifier
from models.model_loader import load_cifar10_model
from utils.datasets import get_cifar10_loaders, loader_to_numpy
from utils.metrics import summarise_attack
from utils.visualization import plot_accuracy_vs_eps, plot_adversarial_examples

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("phase0")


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


def load_model(model_name: str, checkpoint_dir: Path, device: str) -> torch.nn.Module:
    """
    Load a CIFAR-10 pretrained model via models/model_loader.py.

    Downloads the state dict from a pinned GitHub release URL on first run,
    then caches it locally (safe for Stanage compute nodes with no internet).
    """
    return load_cifar10_model(
        model_name=model_name,
        checkpoint_dir=checkpoint_dir,
        device=device,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 0 pilot — FGSM on CIFAR-10")
    p.add_argument("--config",      type=str, default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--num_samples", type=int, default=None,
                   help="Override config num_samples (None = full test set)")
    p.add_argument("--batch_size",  type=int, default=None,
                   help="Override config batch_size")
    p.add_argument("--device",      type=str, default=None,
                   help="Override config device (cuda / cpu / auto)")
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    cfg    = load_config(Path(args.config))
    p0_cfg = cfg["phase0"]

    # ── apply CLI overrides ──────────────────────────────────────────────────
    num_samples = args.num_samples if args.num_samples is not None else p0_cfg.get("num_samples")
    batch_size  = args.batch_size  if args.batch_size  is not None else p0_cfg["batch_size"]
    device_str  = args.device      if args.device      is not None else p0_cfg["device"]
    device      = resolve_device(device_str)

    seed = cfg["seed"]
    set_seed(seed)

    log.info("=" * 60)
    log.info("Phase 0 Pilot — FGSM × ResNet-18 × CIFAR-10")
    log.info(f"  device:      {device}")
    log.info(f"  num_samples: {num_samples or 'full test set (10 000)'}")
    log.info(f"  batch_size:  {batch_size}")
    log.info(f"  seed:        {seed}")
    log.info("=" * 60)

    # ── dataset config ───────────────────────────────────────────────────────
    ds_cfg = cfg["datasets"]["cifar10"]
    mean   = tuple(ds_cfg["mean"])
    std    = tuple(ds_cfg["std"])

    # ── load data ────────────────────────────────────────────────────────────
    log.info("Loading CIFAR-10 test set …")
    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    _, test_loader = get_cifar10_loaders(
        data_dir=str(data_dir),
        batch_size=batch_size,
        num_samples=num_samples,
        seed=seed,
    )
    x_test, y_test = loader_to_numpy(test_loader)
    log.info(f"  Test set shape: {x_test.shape}  labels: {y_test.shape}")

    # ── load model ───────────────────────────────────────────────────────────
    log.info("Loading ResNet-18 (CIFAR-10 pretrained) …")
    ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_dir"]
    model    = load_model("resnet18", ckpt_dir, device)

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

    # ── clean accuracy ───────────────────────────────────────────────────────
    log.info("Evaluating clean accuracy …")
    t0 = time.perf_counter()
    y_pred_clean = np.argmax(classifier.predict(x_test), axis=1)
    clean_acc    = float(np.mean(y_test == y_pred_clean))
    log.info(f"  Clean accuracy: {clean_acc*100:.2f}%  ({time.perf_counter()-t0:.1f}s)")

    # ── FGSM sweep over ε ────────────────────────────────────────────────────
    eps_values = cfg["attacks"]["fgsm"]["eps_values"]
    log.info(f"Starting FGSM ε sweep: {[round(e*255) for e in eps_values]}/255")

    rows: list[dict] = []

    for eps in eps_values:
        eps_label = f"{round(eps*255)}/255"
        log.info(f"  ε = {eps_label} …")

        attack = FGSMAttack(classifier, eps=eps, batch_size=batch_size)

        t_start = time.perf_counter()
        x_adv   = attack.generate(x_test)
        elapsed = time.perf_counter() - t_start

        y_pred_adv = attack.predict(classifier, x_adv)

        row = summarise_attack(
            eps=eps,
            y_true=y_test,
            y_pred_clean=y_pred_clean,
            y_pred_adv=y_pred_adv,
            x_clean=x_test,
            x_adv=x_adv,
            elapsed_sec=elapsed,
        )
        rows.append(row)

        log.info(
            f"    adv_acc={row['adv_acc']*100:.2f}%  "
            f"ASR={row['asr']*100:.2f}%  "
            f"throughput={row['throughput_img_s']:.0f} img/s  "
            f"({elapsed:.1f}s)"
        )

        # Save adversarial example grid for this ε
        fig_dir = REPO_ROOT / cfg["paths"]["results_dir"] / "figures"
        plot_adversarial_examples(
            x_clean=x_test,
            x_adv=x_adv,
            y_true=y_test,
            y_pred_adv=y_pred_adv,
            eps=eps,
            save_path=fig_dir / f"phase0_fgsm_examples_eps{round(eps*255):02d}.png",
        )

    # ── save results CSV ─────────────────────────────────────────────────────
    results_df = pd.DataFrame(rows)

    # Add metadata columns
    results_df.insert(0, "attack",  "FGSM")
    results_df.insert(1, "model",   "ResNet-18")
    results_df.insert(2, "dataset", "CIFAR-10")

    tables_dir = REPO_ROOT / cfg["paths"]["results_dir"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / "phase0_fgsm_cifar10.csv"
    results_df.to_csv(csv_path, index=False)
    log.info(f"Results saved → {csv_path}")

    # ── accuracy vs ε plot ───────────────────────────────────────────────────
    plot_accuracy_vs_eps(
        df=results_df,
        title="Phase 0 — FGSM: ResNet-18 on CIFAR-10",
        save_path=fig_dir / "phase0_fgsm_accuracy_vs_eps.png",
    )

    # ── summary table ────────────────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("SUMMARY")
    log.info("=" * 60)
    print(
        results_df[["eps_over_255", "clean_acc", "adv_acc", "asr", "throughput_img_s"]]
        .rename(columns={
            "eps_over_255":     "eps (/255)",
            "clean_acc":        "Clean Acc",
            "adv_acc":          "Adv Acc",
            "asr":              "ASR",
            "throughput_img_s": "img/s",
        })
        .to_string(index=False, float_format="{:.4f}".format)
    )
    log.info("=" * 60)
    log.info("Phase 0 pilot complete.")


if __name__ == "__main__":
    main()
