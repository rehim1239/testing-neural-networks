"""
experiments/phase4_consolidation/pgd_implementation_check.py
------------------------------------------------------------
Reconciles the two PGD implementations that produce the two robust-accuracy
numbers now quoted in the defence chapter.

The problem this exists to settle
=================================
Both numbers claim to be "PGD robust accuracy at 4/255 on the 5,400-image
EuroSAT test partition", and both are measured against the same checkpoint —
clean accuracy agrees to within 0.15 pp, so it is the same model on the same
population. They disagree by 2.1-8.8 pp, and always in the same direction:

    checkpoint                   selection PGD-10   sweep PGD-40   gap
    resnet18_at_fgsm_eps4              36.78           38.86      +2.08
    vgg16_bn_at_fgsm_eps4              56.54           62.47      +5.93
    mobilenet_v2_at_fgsm_eps4          51.39           58.59      +7.20
    vgg16_bn_at_pgd_eps4               63.31           70.51      +7.20
    resnet18_at_pgd_eps4               47.04           55.28      +8.24
    mobilenet_v2_at_pgd_eps4           53.87           62.66      +8.79

The sweep's 95% CIs are about +/-0.5 pp, so the gap is far outside sampling
noise. It is also backwards: the sweep runs *forty* gradient steps at the same
step size (1/255) at which the selection attack runs *ten*, and more steps of
the same size cannot make an L-inf PGD adversary weaker. Whichever number is
right, the weaker attack is the one that should be reported, and right now the
weaker attack is the one with 4x the compute budget.

    defences/adversarial_training.py : pgd_perturb, hand-written, 10 steps
    attacks/white_box/pgd.py         : ART ProjectedGradientDescent, 40 steps

What this script does
=====================
Runs both implementations against the *same* model on the *same* images at the
same eps, and sweeps the step count so the two are compared like for like.
Because it holds model and data fixed, any surviving difference is attributable
to the implementations, not to the checkpoint or the split.

The baseline checkpoint is enough to answer the question — if the two agree on
an undefended model but diverge on a defended one, the cause is the loss
surface (a masking-adjacent finding, worth its own paragraph); if they diverge
on both, it is a plain implementation discrepancy and the sweep numbers need
regenerating.

Usage (on the cluster, where ART and the checkpoints live). Ask for a GPU —
on a login-node CPU the 40-step leg takes ~13 minutes per checkpoint, and PGD
on a login node is antisocial anyway:

    srun --partition=gpu --qos=gpu --gres=gpu:1 --mem=32G --time=00:30:00 --pty bash
    python experiments/phase4_consolidation/pgd_implementation_check.py \
        --model resnet18 --variant at_pgd_eps4

    # or, to cover the whole grid:
    for m in resnet18 vgg16_bn mobilenet_v2; do
      for v in "" at_pgd_eps4 at_fgsm_eps4; do
        python experiments/phase4_consolidation/pgd_implementation_check.py \
            --model $m --variant "$v"
      done
    done

Exit code is 1 if the two implementations differ by more than --tol at matched
step counts, so it can gate a re-run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from attacks.white_box.fgsm import build_art_classifier  # noqa: E402
from attacks.white_box.pgd import PGDAttack  # noqa: E402
from defences.adversarial_training import NormalizedModel, pgd_perturb  # noqa: E402
from models.model_loader import load_eurosat_model, qualified_model_name  # noqa: E402
from utils.datasets import classes_from_loader, get_eurosat_loaders, loader_to_numpy  # noqa: E402
from utils.repeated_sampling import make_repeated_subsets  # noqa: E402

EPS = 0.01569        # 4/255, the training budget of every eps4 checkpoint
EPS_STEP = 0.00392   # 1/255, identical in both configurations
STEP_COUNTS = (10, 40)

# Everything else — normalisation constants, split fraction, master seed, data
# and checkpoint directories — is read from config/config.yaml rather than
# restated here. EuroSAT's normalisation is dataset-specific
# (mean 0.3444/0.3803/0.4078), not ImageNet's, and hardcoding the wrong pair
# costs ~21 pp of clean accuracy while still "working".
CONFIG = yaml.safe_load((REPO_ROOT / "config" / "config.yaml").read_text())


def take_images(subset_size: int, subset_idx: int):
    """
    Subset `subset_idx` of the canonical repeated-sampling sequence — the very
    subset the attack sweep measured, so the numbers here sit on the sweep's
    scale and can be read against results/<cell>/pgd/tables/raw.csv directly.

    The loader arguments mirror run_eurosat.py exactly: a different
    test_fraction or seed yields a different stratified partition, and the
    subset seeds would then index into a different pool of images.
    """
    ft_cfg = CONFIG["finetune"]["eurosat"]
    _, test_loader = get_eurosat_loaders(
        data_dir=str(REPO_ROOT / CONFIG["paths"]["data_dir"]),
        batch_size=128,
        test_fraction=ft_cfg["test_fraction"],
        seed=CONFIG["seed"],
    )
    x, y = loader_to_numpy(test_loader)
    subsets = make_repeated_subsets(
        x, y, subset_size=subset_size, n_repeats=subset_idx + 1,
        master_seed=CONFIG["seed"],
    )
    s = subsets[subset_idx]
    return (
        torch.from_numpy(s["x"]), torch.from_numpy(s["y"]),
        int(s["seed"]), classes_from_loader(test_loader),
    )


def load_checkpoint(model_name: str, variant: str, device: str, expected_classes):
    """
    Load exactly the way the attack sweep does, class-manifest check included —
    a comparison against a differently-loaded model would prove nothing.
    """
    model = load_eurosat_model(
        model_name, REPO_ROOT / CONFIG["paths"]["checkpoint_dir"], device=device,
        expected_classes=expected_classes, variant=variant or None,
    )
    return model.eval().to(device), qualified_model_name(model_name, variant or None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["resnet18", "vgg16_bn", "mobilenet_v2"])
    ap.add_argument("--variant", default="", help="'' for the baseline, else at_pgd_eps4 / at_fgsm_eps4")
    ap.add_argument("--n-images", type=int, default=1000)
    ap.add_argument("--subset-idx", type=int, default=0,
                    help="which of the canonical 30 subsets to grade on")
    ap.add_argument("--tol", type=float, default=1.0, help="pp gap tolerated at matched step counts")
    ap.add_argument("--out", default="results/tables/pgd_implementation_check.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds_cfg = CONFIG["datasets"]["eurosat"]
    mean, std = tuple(ds_cfg["mean"]), tuple(ds_cfg["std"])

    X, Y, subset_seed, dataset_classes = take_images(args.n_images, args.subset_idx)
    model, tag = load_checkpoint(args.model, args.variant, device, dataset_classes)

    wrapped = NormalizedModel(model, mean, std).to(device).eval()
    with torch.no_grad():
        clean = (wrapped(X.to(device)).argmax(1) == Y.to(device)).float().mean().item()

    art_clf = build_art_classifier(
        model, mean, std,
        (3, ds_cfg["image_size"], ds_cfg["image_size"]), ds_cfg["num_classes"],
        device="gpu" if device == "cuda" else "cpu",
    )

    print(f"\n{tag}   n={len(X)}   subset {args.subset_idx} (seed {subset_seed})   "
          f"device={device}   eps=4/255   eps_step=1/255")
    print(f"clean accuracy: {clean * 100:.2f}%")

    # Cross-check against what the sweep recorded for this exact subset. If the
    # two disagree, this script is grading a different population than the sweep
    # did and every gap below is meaningless — so say so before printing any.
    sweep_raw = Path(f"results/{tag}/pgd/tables/raw.csv")
    if sweep_raw.exists():
        import csv

        with sweep_raw.open() as fh:
            match = [r for r in csv.DictReader(fh) if int(r["subset_seed"]) == subset_seed]
        if match:
            expected = float(match[0]["clean_acc"])
            delta = abs(expected - clean) * 100
            status = "OK" if delta < 0.5 else "MISMATCH"
            print(f"sweep recorded {expected * 100:.2f}% on this subset  ->  {status} ({delta:.2f} pp)")
            if delta >= 0.5:
                print(
                    "\nThis script is not grading the population the sweep graded. "
                    "Fix that before reading anything below."
                )
                return 1
    print()
    print(f"{'steps':>6}  {'hand-written':>13}  {'ART':>8}  {'gap_pp':>7}")

    record = {
        "checkpoint": tag, "n_images": len(X), "subset_idx": args.subset_idx,
        "subset_seed": subset_seed, "clean_acc": clean, "by_steps": {},
    }
    worst = 0.0
    for steps in STEP_COUNTS:
        x_adv = pgd_perturb(
            wrapped, X.to(device), Y.to(device),
            eps=EPS, eps_step=EPS_STEP, num_steps=steps, random_start=True,
        )
        with torch.no_grad():
            own = (wrapped(x_adv).argmax(1) == Y.to(device)).float().mean().item()

        art_adv = PGDAttack(
            art_clf, eps=EPS, max_iter=steps, eps_step=EPS_STEP, batch_size=64,
        ).generate(X.numpy())
        art = (np.argmax(art_clf.predict(art_adv), axis=1) == Y.numpy()).mean()

        gap = (art - own) * 100
        worst = max(worst, abs(gap))
        record["by_steps"][steps] = {
            "handwritten_adv_acc": own,
            "art_adv_acc": float(art),
            "gap_pp": gap,
            "art_linf_realised": float(np.abs(art_adv - X.numpy()).max()),
        }
        print(f"{steps:>6}  {own * 100:>12.2f}%  {art * 100:>7.2f}%  {gap:>+7.2f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing[tag] = record
    out.write_text(json.dumps(existing, indent=2))
    print(f"\nwritten to {out}")

    if worst > args.tol:
        print(
            f"\nDISAGREEMENT: {worst:.2f} pp at a matched step count, above the "
            f"{args.tol} pp tolerance. The two implementations are not measuring "
            f"the same quantity — reconcile before quoting either number."
        )
        return 1
    print(f"\nAGREE within {args.tol} pp at matched step counts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
