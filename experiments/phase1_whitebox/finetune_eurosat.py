"""
Fine-tune an ImageNet-pretrained backbone on EuroSAT.

EuroSAT has no published pretrained checkpoints, so — per the experimental
design (§3.1) — each model is produced by fine-tuning an ImageNet-pretrained
backbone under one shared recipe (same optimiser, LR schedule, augmentation
and epoch count for every architecture). This script fine-tunes one model at
a time and records the recipe and resulting clean accuracy alongside the
checkpoint.

Usage
-----
    python experiments/phase1_whitebox/finetune_eurosat.py
    python experiments/phase1_whitebox/finetune_eurosat.py --model resnet18 --epochs 15
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

# ── repo root on sys.path ────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from models.model_loader import build_eurosat_architecture, write_class_manifest
from utils.datasets import classes_from_loader, get_eurosat_loaders

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("finetune_eurosat")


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


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float]:
    """
    One pass over `loader`. Trains if `optimizer` is given, else evaluates.

    Normalisation is applied here (not baked into the dataset transform) so
    the raw [0,1] tensors it consumes match exactly what the ART classifier
    wrapper feeds the model during attack evaluation.
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(is_train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            x_norm = (x - mean) / std

            logits = model(x_norm)
            loss = criterion(logits, y)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)

    return total_loss / n, correct / n


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune an ImageNet-pretrained backbone on EuroSAT")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--model",  type=str, default="resnet18",
                    choices=["resnet18", "vgg16_bn", "mobilenet_v2"])
    p.add_argument("--epochs",     type=int, default=None, help="Override config epochs")
    p.add_argument("--batch_size", type=int, default=None, help="Override config batch_size")
    p.add_argument("--device",     type=str, default=None, help="Override config device (cuda / cpu / auto)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg  = load_config(Path(args.config))
    ft_cfg = cfg["finetune"]["eurosat"]

    epochs     = args.epochs     if args.epochs     is not None else ft_cfg["epochs"]
    batch_size = args.batch_size if args.batch_size  is not None else ft_cfg["batch_size"]
    device     = resolve_device(args.device if args.device is not None else "auto")

    seed = cfg["seed"]
    set_seed(seed)

    ds_cfg = cfg["datasets"]["eurosat"]
    mean = tuple(ds_cfg["mean"])
    std  = tuple(ds_cfg["std"])

    log.info("=" * 60)
    log.info(f"EuroSAT fine-tuning — {args.model}")
    log.info(f"  device:        {device}")
    log.info(f"  epochs:        {epochs}")
    log.info(f"  batch_size:    {batch_size}")
    log.info(f"  optimizer:     {ft_cfg['optimizer']}  lr={ft_cfg['lr']}  "
              f"momentum={ft_cfg['momentum']}  weight_decay={ft_cfg['weight_decay']}")
    log.info(f"  lr_schedule:   {ft_cfg['lr_schedule']}")
    log.info(f"  augment:       {ft_cfg['augment']}")
    log.info(f"  test_fraction: {ft_cfg['test_fraction']}")
    log.info(f"  seed:          {seed}")
    log.info("=" * 60)

    # ── data ─────────────────────────────────────────────────────────────────
    log.info("Loading EuroSAT (stratified split, first run downloads ~90 MB) …")
    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    train_loader, test_loader = get_eurosat_loaders(
        data_dir=str(data_dir),
        batch_size=batch_size,
        test_fraction=ft_cfg["test_fraction"],
        seed=seed,
        augment_train=ft_cfg["augment"],
    )
    log.info(f"  train: {len(train_loader.dataset)} images   test: {len(test_loader.dataset)} images")

    # The class ordering ImageFolder saw here is what fixes the meaning of this
    # model's output indices forever after; record it so evaluation on another
    # machine can prove its dataset agrees (see write_class_manifest).
    classes = classes_from_loader(train_loader)
    log.info(f"  classes: {len(classes)} — {classes}")

    # ── model ────────────────────────────────────────────────────────────────
    model = build_eurosat_architecture(args.model, num_classes=ds_cfg["num_classes"])
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"  Model params: {n_params:,}")

    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t  = torch.tensor(std,  device=device).view(1, 3, 1, 1)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=ft_cfg["lr"],
        momentum=ft_cfg["momentum"],
        weight_decay=ft_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── train ────────────────────────────────────────────────────────────────
    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, mean_t, std_t, device, criterion, optimizer)
        scheduler.step()
        log.info(
            f"  epoch {epoch:2d}/{epochs}  train_loss={train_loss:.4f}  "
            f"train_acc={train_acc*100:.2f}%  lr={scheduler.get_last_lr()[0]:.5f}"
        )
    elapsed = time.perf_counter() - t0

    # ── evaluate ─────────────────────────────────────────────────────────────
    test_loss, test_acc = run_epoch(model, test_loader, mean_t, std_t, device, criterion, optimizer=None)
    log.info(f"Fine-tuning complete in {elapsed/60:.1f} min — test (clean) accuracy: {test_acc*100:.2f}%")

    # ── save checkpoint + recipe record ─────────────────────────────────────
    ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{args.model}_eurosat.pt"
    torch.save(model.state_dict(), ckpt_path)
    log.info(f"Checkpoint saved -> {ckpt_path}")

    manifest_path = write_class_manifest(
        args.model, ckpt_dir, classes,
        n_images=len(train_loader.dataset) + len(test_loader.dataset),
        n_train=len(train_loader.dataset),
        n_test=len(test_loader.dataset),
        seed=seed,
        test_fraction=ft_cfg["test_fraction"],
        clean_accuracy=round(test_acc, 4),
    )
    log.info(f"Class manifest saved -> {manifest_path}")

    record = {
        "model":          args.model,
        "dataset":        "EuroSAT",
        "classes":        classes,
        "seed":           seed,
        "epochs":         epochs,
        "batch_size":     batch_size,
        "optimizer":      ft_cfg["optimizer"],
        "lr":             ft_cfg["lr"],
        "momentum":       ft_cfg["momentum"],
        "weight_decay":   ft_cfg["weight_decay"],
        "lr_schedule":    ft_cfg["lr_schedule"],
        "augment":        ft_cfg["augment"],
        "test_fraction":  ft_cfg["test_fraction"],
        "n_train":        len(train_loader.dataset),
        "n_test":         len(test_loader.dataset),
        "test_loss":      round(test_loss, 4),
        "clean_accuracy": round(test_acc, 4),
        "train_time_min": round(elapsed / 60, 2),
    }
    tables_dir = REPO_ROOT / cfg["paths"]["results_dir"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    record_path = tables_dir / f"finetune_{args.model}_eurosat.json"
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2)
    log.info(f"Recipe + accuracy record saved -> {record_path}")


if __name__ == "__main__":
    main()
