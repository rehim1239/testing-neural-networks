"""
experiments/phase4_consolidation/art_gradient_probe.py
-------------------------------------------------------
Finds *why* ART's PGD is ~9.5 pp weaker than defences/adversarial_training.py's
`pgd_perturb` on the same model, images and budget (see
pgd_implementation_check.py, which establishes *that* it is).

Both attacks are sign-of-gradient ascent inside the same L-inf ball, so there
are only a few places a difference can hide. This probe checks each in turn and
prints which one fires:

  1. realised perturbation size — is ART actually reaching the eps it was
     given, or stopping short? (a projection or clipping mismatch)
  2. BatchNorm mode during gradient computation — if ART leaves the model in
     train() mode, BN uses batch statistics rather than the running estimates,
     so the gradients belong to a slightly different function than the one
     under evaluation. This is the classic ART gotcha and it also silently
     mutates the running stats.
  3. gradient agreement — the fraction of pixels where the two paths disagree
     on the *sign* of dL/dx. Sign is all PGD uses, so if the signs agree the
     step directions are identical and the cause is elsewhere (projection,
     start point, step accounting). If they disagree, the two paths are
     climbing different surfaces.
  4. random start — ART's num_random_init=1 versus a deterministic start, to
     see how much of the gap is the starting point rather than the ascent.

Run it on the same checkpoint that showed the gap:

    python experiments/phase4_consolidation/art_gradient_probe.py \
        --model resnet18 --variant at_pgd_eps4

It only needs a couple of batches, so it is fast even on CPU.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from attacks.white_box.fgsm import build_art_classifier  # noqa: E402
from attacks.white_box.pgd import PGDAttack  # noqa: E402
from defences.adversarial_training import NormalizedModel, pgd_perturb  # noqa: E402
from models.model_loader import load_eurosat_model  # noqa: E402
from utils.datasets import classes_from_loader, get_eurosat_loaders, loader_to_numpy  # noqa: E402
from utils.repeated_sampling import make_repeated_subsets  # noqa: E402

CONFIG = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())
EPS = 0.01569
EPS_STEP = 0.00392


def bn_modules_in_train_mode(model: nn.Module) -> int:
    return sum(
        1 for m in model.modules()
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)) and m.training
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet18", "vgg16_bn", "mobilenet_v2"])
    ap.add_argument("--variant", default="")
    ap.add_argument("--n-images", type=int, default=256)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds_cfg = CONFIG["datasets"]["eurosat"]
    mean, std = tuple(ds_cfg["mean"]), tuple(ds_cfg["std"])
    ft_cfg = CONFIG["finetune"]["eurosat"]

    _, test_loader = get_eurosat_loaders(
        data_dir=str(REPO_ROOT / CONFIG["paths"]["data_dir"]),
        batch_size=128, test_fraction=ft_cfg["test_fraction"], seed=CONFIG["seed"],
    )
    x_pool, y_pool = loader_to_numpy(test_loader)
    subset = make_repeated_subsets(
        x_pool, y_pool, subset_size=args.n_images, n_repeats=1, master_seed=CONFIG["seed"],
    )[0]
    X = torch.from_numpy(subset["x"])
    Y = torch.from_numpy(subset["y"])

    model = load_eurosat_model(
        args.model, REPO_ROOT / CONFIG["paths"]["checkpoint_dir"], device=device,
        expected_classes=classes_from_loader(test_loader), variant=args.variant or None,
    )
    wrapped = NormalizedModel(model, mean, std).to(device).eval()
    art_clf = build_art_classifier(
        model, mean, std, (3, ds_cfg["image_size"], ds_cfg["image_size"]),
        ds_cfg["num_classes"], device="gpu" if device == "cuda" else "cpu",
    )

    print(f"\n=== {args.model} {args.variant or '<baseline>'}   n={len(X)}   device={device} ===\n")

    # ── 2. BN mode, observed across an actual ART attack call ────────────────
    before = bn_modules_in_train_mode(model)
    art_adv = PGDAttack(art_clf, eps=EPS, max_iter=10, eps_step=EPS_STEP, batch_size=64).generate(X.numpy())
    during_or_after = bn_modules_in_train_mode(model)
    print("2. BatchNorm mode")
    print(f"     BN layers in train() before ART generate : {before}")
    print(f"     BN layers in train() after  ART generate : {during_or_after}")
    if during_or_after:
        print("     ^ ART left BN in train mode — batch statistics, and running stats mutated")
    model.eval()

    # ── 1. realised perturbation ─────────────────────────────────────────────
    own_adv = pgd_perturb(
        wrapped, X.to(device), Y.to(device),
        eps=EPS, eps_step=EPS_STEP, num_steps=10, random_start=True,
    ).detach().cpu().numpy()
    art_linf = np.abs(art_adv - X.numpy()).reshape(len(X), -1).max(axis=1)
    own_linf = np.abs(own_adv - X.numpy()).reshape(len(X), -1).max(axis=1)
    print("\n1. realised L-inf (budget is 0.01569)")
    print(f"     ART          mean {art_linf.mean():.5f}   min {art_linf.min():.5f}   max {art_linf.max():.5f}")
    print(f"     hand-written mean {own_linf.mean():.5f}   min {own_linf.min():.5f}   max {own_linf.max():.5f}")
    short = (art_linf < EPS * 0.99).mean()
    if short > 0.01:
        print(f"     ^ {short * 100:.1f}% of ART's examples stop short of the budget")

    # ── 3. gradient sign agreement at the clean point ────────────────────────
    xb, yb = X[:64].to(device), Y[:64].to(device)
    art_grad = art_clf.loss_gradient(X[:64].numpy(), np.eye(10)[Y[:64].numpy()])
    model.eval()
    xv = xb.clone().requires_grad_(True)
    loss = nn.CrossEntropyLoss()(wrapped(xv), yb)
    own_grad = torch.autograd.grad(loss, xv)[0].cpu().numpy()

    agree = (np.sign(art_grad) == np.sign(own_grad)).mean()
    both_nonzero = (np.sign(art_grad) != 0) & (np.sign(own_grad) != 0)
    agree_nz = (np.sign(art_grad) == np.sign(own_grad))[both_nonzero].mean()
    cos = float(
        (art_grad.ravel() @ own_grad.ravel())
        / (np.linalg.norm(art_grad.ravel()) * np.linalg.norm(own_grad.ravel()) + 1e-12)
    )
    print("\n3. gradient agreement at the clean point (sign is all PGD uses)")
    print(f"     sign agreement          : {agree * 100:.2f}%")
    print(f"     sign agreement (nonzero): {agree_nz * 100:.2f}%")
    print(f"     cosine similarity       : {cos:+.4f}")
    print(f"     magnitude ratio |ART|/|own| : {np.linalg.norm(art_grad) / (np.linalg.norm(own_grad) + 1e-12):.4f}")
    if agree_nz < 0.95:
        print("     ^ the two paths are climbing different surfaces")

    # ── 4. random start ──────────────────────────────────────────────────────
    print("\n4. random start (adv accuracy, 10 steps)")
    for n_init in (0, 1):
        adv = PGDAttack(
            art_clf, eps=EPS, max_iter=10, eps_step=EPS_STEP, batch_size=64,
        )
        adv._attack.num_random_init = n_init
        a = adv.generate(X.numpy())
        model.eval()
        acc = (np.argmax(art_clf.predict(a), axis=1) == Y.numpy()).mean()
        print(f"     ART num_random_init={n_init}: {acc * 100:.2f}%")
    own_acc = (
        wrapped(torch.from_numpy(own_adv).to(device)).argmax(1) == Y.to(device)
    ).float().mean().item()
    print(f"     hand-written (random start): {own_acc * 100:.2f}%")

    # ── 5. which label is the loss maximised against? ────────────────────────
    # attacks/white_box/*.py all call generate(x=x) with no y, so ART falls back
    # to y = estimator.predict(x) — the model's PREDICTED label. That is the
    # standard anti-label-leaking convention and it is harmless at 98% clean
    # accuracy. On a defended model at 70% it is not: for the ~30% of images
    # the model already gets wrong, ART maximises loss away from the *wrong*
    # class, which can push them back onto the true one and count as "robust".
    # pgd_perturb maximises against the true label throughout.
    print("\n5. true labels vs ART's predicted-label fallback (10 steps)")
    y_onehot = np.eye(ds_cfg["num_classes"])[Y.numpy()]
    adv_true = PGDAttack(
        art_clf, eps=EPS, max_iter=10, eps_step=EPS_STEP, batch_size=64,
    )._attack.generate(x=X.numpy(), y=y_onehot)
    model.eval()

    pred_clean = np.argmax(art_clf.predict(X.numpy()), axis=1)
    correct_mask = pred_clean == Y.numpy()
    acc_true = (np.argmax(art_clf.predict(adv_true), axis=1) == Y.numpy()).mean()
    acc_fallback = (np.argmax(art_clf.predict(art_adv), axis=1) == Y.numpy()).mean()

    print(f"     ART, y omitted (predicted-label fallback): {acc_fallback * 100:.2f}%")
    print(f"     ART, y = true labels                     : {acc_true * 100:.2f}%")
    print(f"     hand-written (always true labels)        : {own_acc * 100:.2f}%")
    print(f"     gap closed by passing true labels        : "
          f"{(acc_fallback - acc_true) * 100:+.2f} pp")

    # Restricted to images the model already classified correctly, predicted and
    # true labels coincide, so the two must agree there. If they do, the whole
    # effect lives in the originally-misclassified images — which also means the
    # sweep's ASR (defined over correctly-classified images only) is unaffected
    # while its adv_acc is.
    print(f"\n     on the {correct_mask.sum()} originally-CORRECT images "
          f"({correct_mask.mean() * 100:.1f}%):")
    for name, adv in (("y omitted", art_adv), ("y = true", adv_true)):
        acc = (np.argmax(art_clf.predict(adv[correct_mask]), axis=1) == Y.numpy()[correct_mask]).mean()
        print(f"       ART {name:11}: {acc * 100:.2f}%")
    wrong = ~correct_mask
    if wrong.sum():
        print(f"     on the {wrong.sum()} originally-MISCLASSIFIED images:")
        for name, adv in (("y omitted", art_adv), ("y = true", adv_true)):
            acc = (np.argmax(art_clf.predict(adv[wrong]), axis=1) == Y.numpy()[wrong]).mean()
            print(f"       ART {name:11}: {acc * 100:.2f}%  <- 'robust' images the attack never aimed at")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
