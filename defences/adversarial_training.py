"""
Adversarial training on EuroSAT (RQ4).

Fine-tunes an ImageNet-pretrained backbone with adversarial examples generated
on-the-fly by an inner L∞ attack, under the same shared recipe as
experiments/phase1_whitebox/finetune_eurosat.py (same optimiser, LR schedule,
augmentation — design §3.1), with two declared deviations:

  * epochs 15 → 30 — adversarial training converges more slowly;
  * best-robust checkpoint selection: after every epoch, PGD-10 robust
    accuracy is measured on a stratified robust-validation split carved from
    the *training* partition, and the argmax epoch's weights are kept. This
    guards against robust overfitting (Rice, Wong & Kolter 2020). The
    5,400-image test partition is never touched during training or selection.

Two variants (config `defences.adversarial_training.variants`):

  * at_pgd  — PGD-7, ε=4/255, step 1/255, random start (Madry et al. 2018).
              The matched defence and the main RQ4 result.
  * at_fgsm — single-step FGSM at ε=4/255. The diagnostic: expected to
              catastrophically overfit (high measured robustness under FGSM,
              collapse under PGD/C&W).

The training budget is 4/255, not the CIFAR-10-standard 8/255 — recalibrated to
this dataset's ~2.5/255 decision margin; see the justification comment on
`defences.adversarial_training` in config.yaml. The 8/255 checkpoints are kept
as `*_eps8_*` for that argument. The *evaluation* grid is separate and still
spans ε ∈ {2, 4, 8, 16}/255, so robustness is reported both inside and outside
the training budget.

The inner attack perturbs in the same [0,1] pixel space the evaluation
attacks use: normalisation lives inside `NormalizedModel`, mirroring the ART
classifier's `preprocessing=` + `clip_values=(0,1)` wrapping, so the training
budget is exactly the evaluation budget.

Checkpoints and manifests are written under a variant-qualified model name
`<model>_<variant>_eps<N>`, where N is the training budget in /255 units. The
budget is part of the checkpoint's identity: retraining the same variant at a
different eps produces a *new* checkpoint rather than replacing the old one,
so a recalibrated budget never silently invalidates sweeps already run against
the previous value. With `defences.adversarial_training.variants.at_pgd.eps`
= 0.01569, `resnet18 --variant at_pgd` produces
    models/checkpoints/resnet18_at_pgd_eps4_eurosat.pt (+ .classes.json)
    results/tables/finetune_resnet18_at_pgd_eps4_eurosat.json
and the attack sweep evaluates it via `--variant at_pgd_eps4`, writing to
results/resnet18_at_pgd_eps4/<attack>/ without touching the baseline results.

Usage
-----
    python defences/adversarial_training.py --model resnet18 --variant at_pgd
    python defences/adversarial_training.py --model resnet18 --variant at_pgd --seed 43
    python defences/adversarial_training.py --model resnet18 --variant at_pgd --overwrite
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

# ── repo root on sys.path ────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from models.model_loader import build_eurosat_architecture, write_class_manifest
from utils.datasets import classes_from_loader, get_eurosat_train_val_loaders

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("adversarial_training")


class NormalizedModel(nn.Module):
    """
    Backbone with per-channel normalisation folded into the forward pass, so
    the module consumes raw [0,1] tensors — the same contract the ART
    classifier gives the evaluation attacks via `preprocessing=`. The inner
    attack differentiates through this wrapper, which is what keeps the
    training ε in [0,1] pixel space rather than normalised space.
    """

    def __init__(self, model: nn.Module, mean: tuple[float, ...], std: tuple[float, ...]) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model((x - self.mean) / self.std)


def pgd_perturb(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    eps_step: float,
    num_steps: int,
    random_start: bool,
) -> torch.Tensor:
    """
    L∞ PGD in [0,1] pixel space against `model` (a NormalizedModel).
    FGSM is the num_steps=1, eps_step=eps, random_start=False special case.

    The model is put in eval mode for generation (frozen BN statistics — the
    intermediate attack forwards must not pollute the running stats the
    evaluation attacks will later see) and restored afterwards.
    """
    was_training = model.training
    model.eval()

    # enable_grad guards against an ambient torch.no_grad() caller (e.g. the
    # robust-val accuracy pass), which would otherwise make every perturbation
    # silently zero.
    with torch.enable_grad():
        x_adv = x.detach().clone()
        if random_start:
            x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
            x_adv = x_adv.clamp(0.0, 1.0)

        for _ in range(num_steps):
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(model(x_adv), y)
            grad = torch.autograd.grad(loss, x_adv)[0]
            x_adv = x_adv.detach() + eps_step * grad.sign()
            x_adv = torch.min(torch.max(x_adv, x - eps), x + eps).clamp(0.0, 1.0)

    if was_training:
        model.train()
    return x_adv.detach()


def make_inner_attack(variant_cfg: dict):
    """Bind the variant's inner-attack parameters into a (model, x, y) -> x_adv fn."""
    kind = variant_cfg["attack"]
    eps = float(variant_cfg["eps"])
    if kind == "fgsm":
        return lambda model, x, y: pgd_perturb(
            model, x, y, eps=eps, eps_step=eps, num_steps=1, random_start=False,
        )
    if kind == "pgd":
        return lambda model, x, y: pgd_perturb(
            model, x, y,
            eps=eps,
            eps_step=float(variant_cfg["eps_step"]),
            num_steps=int(variant_cfg["num_steps"]),
            random_start=bool(variant_cfg.get("random_start", True)),
        )
    raise ValueError(f"Unknown inner attack '{kind}' (expected 'fgsm' or 'pgd')")


@torch.no_grad()
def clean_accuracy(model: nn.Module, loader, device: str) -> float:
    model.eval()
    correct, n = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        n += x.size(0)
    return correct / n


def robust_accuracy(
    model: nn.Module, loader, device: str, sel_cfg: dict,
) -> float:
    """PGD robust accuracy of `model` on `loader`, at the selection budget."""
    model.eval()
    correct, n = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        x_adv = pgd_perturb(
            model, x, y,
            eps=float(sel_cfg["eps"]),
            eps_step=float(sel_cfg["eps_step"]),
            num_steps=int(sel_cfg["num_steps"]),
            random_start=True,
        )
        with torch.no_grad():
            correct += (model(x_adv).argmax(1) == y).sum().item()
        n += x.size(0)
    return correct / n


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(cfg_device: str | None) -> str:
    if cfg_device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return cfg_device


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Adversarially fine-tune a backbone on EuroSAT (RQ4)")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--model",  type=str, default="resnet18",
                   choices=["resnet18", "vgg16_bn", "mobilenet_v2"])
    p.add_argument("--variant", type=str, required=True, choices=["at_pgd", "at_fgsm"])
    p.add_argument("--epochs",     type=int, default=None, help="Override config epochs")
    p.add_argument("--batch_size", type=int, default=None, help="Override config batch_size")
    p.add_argument("--seed",       type=int, default=None,
                   help="Override config seed. A non-default seed suffixes the variant slug "
                        "(e.g. at_pgd_s43) so training-variance runs never overwrite the "
                        "reference checkpoint.")
    p.add_argument("--device",     type=str, default=None, help="cuda / cpu / auto")
    p.add_argument("--overwrite", action="store_true",
                   help="replace an existing checkpoint of the same name. Without this the "
                        "run aborts before training rather than destroying a checkpoint that "
                        "attack sweeps may already have been run against.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ft_cfg = cfg["finetune"]["eurosat"]
    at_cfg = cfg["defences"]["adversarial_training"]
    variant_cfg = at_cfg["variants"][args.variant]
    sel_cfg = at_cfg["selection"]

    epochs     = args.epochs     if args.epochs     is not None else at_cfg["epochs"]
    batch_size = args.batch_size if args.batch_size is not None else ft_cfg["batch_size"]
    device     = resolve_device(args.device)

    seed = args.seed if args.seed is not None else cfg["seed"]
    set_seed(seed)

    # The training budget is part of the checkpoint's identity — retraining a
    # variant at a recalibrated eps must produce a new checkpoint, not silently
    # replace one that sweeps have already been run against. Rendered in /255
    # units to match how every budget in this project is reported.
    eps_tag = f"eps{round(float(variant_cfg['eps']) * 255)}"
    # Non-default seeds get their own slug so the 3-seed ResNet variance runs
    # coexist with the reference checkpoint instead of replacing it.
    variant_slug = f"{args.variant}_{eps_tag}"
    if seed != cfg["seed"]:
        variant_slug += f"_s{seed}"
    qualified = f"{args.model}_{variant_slug}"

    # Checked before any training happens: failing 8 minutes in would be no
    # protection at all.
    ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_dir"]
    ckpt_path = ckpt_dir / f"{qualified}_eurosat.pt"
    if ckpt_path.exists() and not args.overwrite:
        raise SystemExit(
            f"refusing to overwrite {ckpt_path}\n"
            f"  A checkpoint with this name already exists, and attack sweeps may have\n"
            f"  been run against it. Pass --overwrite to replace it deliberately, or\n"
            f"  change the variant's eps in config.yaml to train alongside it."
        )

    ds_cfg = cfg["datasets"]["eurosat"]
    mean, std = tuple(ds_cfg["mean"]), tuple(ds_cfg["std"])

    log.info("=" * 60)
    log.info(f"EuroSAT adversarial training — {qualified}")
    log.info(f"  inner attack:  {variant_cfg}")
    log.info(f"  selection:     PGD-{sel_cfg['num_steps']} @ eps={sel_cfg['eps']:.5f} on robust-val")
    log.info(f"  device:        {device}")
    log.info(f"  epochs:        {epochs}")
    log.info(f"  batch_size:    {batch_size}")
    log.info(f"  optimizer:     {ft_cfg['optimizer']}  lr={ft_cfg['lr']}  "
             f"momentum={ft_cfg['momentum']}  weight_decay={ft_cfg['weight_decay']}")
    log.info(f"  seed:          {seed}")
    log.info("=" * 60)

    # ── data: canonical split + robust-val carved from the train partition ───
    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    train_loader, robust_val_loader, test_loader = get_eurosat_train_val_loaders(
        data_dir=str(data_dir),
        batch_size=batch_size,
        test_fraction=ft_cfg["test_fraction"],
        robust_val_fraction=at_cfg["robust_val_fraction"],
        seed=cfg["seed"],  # the *split* seed stays fixed even for variance runs
        augment_train=ft_cfg["augment"],
    )
    log.info(f"  train: {len(train_loader.dataset)}   robust-val: {len(robust_val_loader.dataset)}   "
             f"test: {len(test_loader.dataset)}")
    classes = classes_from_loader(train_loader)

    # ── model ────────────────────────────────────────────────────────────────
    backbone = build_eurosat_architecture(args.model, num_classes=ds_cfg["num_classes"])
    model = NormalizedModel(backbone, mean, std).to(device)

    inner_attack = make_inner_attack(variant_cfg)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        backbone.parameters(),
        lr=ft_cfg["lr"],
        momentum=ft_cfg["momentum"],
        weight_decay=ft_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # ── adversarial training with best-robust checkpoint selection ───────────
    best_robust_acc = -1.0
    best_epoch = -1
    best_state: dict | None = None
    history: list[dict] = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            x_adv = inner_attack(model, x, y)

            logits = model(x_adv)
            loss = criterion(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            n += x.size(0)
        scheduler.step()

        val_robust = robust_accuracy(model, robust_val_loader, device, sel_cfg)
        history.append({
            "epoch": epoch,
            "train_adv_loss": round(total_loss / n, 4),
            "train_adv_acc":  round(correct / n, 4),
            "val_robust_acc": round(val_robust, 4),
        })
        marker = ""
        if val_robust > best_robust_acc:
            best_robust_acc = val_robust
            best_epoch = epoch
            best_state = copy.deepcopy(backbone.state_dict())
            marker = "  *best*"
        log.info(
            f"  epoch {epoch:2d}/{epochs}  adv_loss={total_loss/n:.4f}  "
            f"adv_acc={correct/n*100:.2f}%  val_robust={val_robust*100:.2f}%  "
            f"lr={scheduler.get_last_lr()[0]:.5f}{marker}"
        )
    elapsed = time.perf_counter() - t0

    assert best_state is not None
    backbone.load_state_dict(best_state)
    log.info(f"Selected epoch {best_epoch} (robust-val PGD-{sel_cfg['num_steps']} "
             f"accuracy {best_robust_acc*100:.2f}%)")

    # ── final evaluation of the selected checkpoint ──────────────────────────
    test_clean = clean_accuracy(model, test_loader, device)
    test_robust = robust_accuracy(model, test_loader, device, sel_cfg)
    log.info(f"Adversarial training complete in {elapsed/60:.1f} min — "
             f"test clean {test_clean*100:.2f}%, test PGD-{sel_cfg['num_steps']} "
             f"robust {test_robust*100:.2f}%")

    # ── save checkpoint + manifests under the variant-qualified name ─────────
    # ckpt_dir / ckpt_path were resolved before training so the overwrite guard
    # could run first.
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(backbone.state_dict(), ckpt_path)
    log.info(f"Checkpoint saved -> {ckpt_path}")

    n_total = (len(train_loader.dataset) + len(robust_val_loader.dataset)
               + len(test_loader.dataset))
    manifest_path = write_class_manifest(
        qualified, ckpt_dir, classes,
        n_images=n_total,
        n_train=len(train_loader.dataset) + len(robust_val_loader.dataset),
        n_test=len(test_loader.dataset),
        seed=cfg["seed"],
        test_fraction=ft_cfg["test_fraction"],
        clean_accuracy=round(test_clean, 4),
    )
    log.info(f"Class manifest saved -> {manifest_path}")

    record = {
        "model":            args.model,
        "variant":          variant_slug,
        "dataset":          "EuroSAT",
        "classes":          classes,
        "seed":             seed,
        "split_seed":       cfg["seed"],
        "epochs":           epochs,
        "batch_size":       batch_size,
        "optimizer":        ft_cfg["optimizer"],
        "lr":               ft_cfg["lr"],
        "momentum":         ft_cfg["momentum"],
        "weight_decay":     ft_cfg["weight_decay"],
        "lr_schedule":      ft_cfg["lr_schedule"],
        "augment":          ft_cfg["augment"],
        "test_fraction":    ft_cfg["test_fraction"],
        "inner_attack":     dict(variant_cfg),
        "selection_attack": dict(sel_cfg),
        "robust_val_fraction": at_cfg["robust_val_fraction"],
        "selected_epoch":   best_epoch,
        "val_robust_acc":   round(best_robust_acc, 4),
        "n_train":          len(train_loader.dataset) + len(robust_val_loader.dataset),
        "n_test":           len(test_loader.dataset),
        "clean_accuracy":   round(test_clean, 4),
        "test_robust_acc":  round(test_robust, 4),
        "train_time_min":   round(elapsed / 60, 2),
        "history":          history,
    }
    tables_dir = REPO_ROOT / cfg["paths"]["results_dir"] / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    record_path = tables_dir / f"finetune_{qualified}_eurosat.json"
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2)
    log.info(f"Recipe + accuracy record saved -> {record_path}")


if __name__ == "__main__":
    main()
