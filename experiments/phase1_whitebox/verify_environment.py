"""
Pre-flight check: is this machine set up to produce valid EuroSAT results?

Run this ONCE on any new machine (a new cluster, a fresh Colab runtime, a new
scratch filesystem) before submitting attack jobs. It takes under a minute and
catches the failure mode that is otherwise invisible: a copy of EuroSAT whose
class directories don't match the ones a checkpoint was fine-tuned against.

Class indices come from ImageFolder's directory ordering, so a missing or
partial class directory renumbers every class after it. A model trained
elsewhere then scores ~0% instead of ~95% - and because ASR is defined over
correctly-classified clean images, every attack in the sweep reports ASR = 0.0
while appearing to run perfectly. Hours of GPU time, a full set of CSVs, no
usable results.

Usage
-----
    python experiments/phase1_whitebox/verify_environment.py
    python experiments/phase1_whitebox/verify_environment.py --model vgg16_bn
    python experiments/phase1_whitebox/verify_environment.py --write-manifest

Exits 0 if everything checks out, 1 (listing every discrepancy) otherwise.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torchvision import datasets

# ── repo root on sys.path ────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from attacks.white_box.fgsm import build_art_classifier
from models.model_loader import (
    class_manifest_path,
    load_eurosat_model,
    read_class_manifest,
    write_class_manifest,
)
from utils.datasets import (
    EUROSAT_CLASS_COUNTS,
    EUROSAT_CLASSES,
    classes_from_loader,
    get_eurosat_loaders,
    loader_to_numpy,
    verify_eurosat_dataset,
)
from utils.repeated_sampling import make_repeated_subsets
from utils.sanity import load_finetune_record

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("verify_environment")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify this machine's EuroSAT setup before running attacks")
    p.add_argument("--config", type=str, default=str(REPO_ROOT / "config" / "config.yaml"))
    p.add_argument("--model",  type=str, default=None, help="Model to check (default: config phase1.model)")
    p.add_argument(
        "--subset_size", type=int, default=1000,
        help="Images to measure clean accuracy on, drawn with the same protocol the runners use",
    )
    p.add_argument(
        "--write-manifest", action="store_true",
        help="Write the checkpoint's class manifest from this machine's dataset. Only allowed "
             "when every other check passes, so a wrong ordering can never be stamped onto a "
             "checkpoint - run it on the machine the model was fine-tuned on.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    p1_cfg = cfg["phase1"]
    ds_cfg = cfg["datasets"]["eurosat"]
    ft_cfg = cfg["finetune"]["eurosat"]
    model_name = args.model or p1_cfg["model"]
    seed = cfg["seed"]
    data_dir = REPO_ROOT / cfg["paths"]["data_dir"]
    ckpt_dir = REPO_ROOT / cfg["paths"]["checkpoint_dir"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    failures: list[str] = []

    print("=" * 72)
    print(f"EuroSAT environment check - model={model_name}  device={device}")
    print(f"  repo:  {REPO_ROOT}")
    print(f"  data:  {data_dir}")
    print("=" * 72)

    # ── 1. dataset integrity ─────────────────────────────────────────────────
    print("\n[1/4] Dataset")
    try:
        ds = datasets.EuroSAT(root=str(data_dir), download=False)
    except Exception as exc:  # noqa: BLE001 - report, don't crash, so later checks still print
        print(f"  FAIL - could not open EuroSAT at {data_dir}: {exc}")
        print(f"\n  Fetch it (needs internet - usually a login node, not a compute node):")
        print(f"    python -c \"from utils.datasets import get_eurosat_loaders; "
              f"get_eurosat_loaders(data_dir='{data_dir}', download=True)\"")
        return 1

    # strict=False so every problem is reported at once rather than the first.
    facts = verify_eurosat_dataset(ds, strict=False)
    print(f"  root:     {facts['root']}")
    print(f"  images:   {facts['n_images']}  (expected {sum(EUROSAT_CLASS_COUNTS.values())})")
    print(f"  classes:  {len(facts['classes'])}  (expected {len(EUROSAT_CLASSES)})")
    print(f"  {'class':<24} {'idx':>4} {'found':>8} {'expected':>9}")
    for name in EUROSAT_CLASSES:
        idx = facts["class_to_idx"].get(name)
        found = facts["counts"].get(name, 0)
        expected = EUROSAT_CLASS_COUNTS[name]
        flag = "" if found == expected else "   <-- MISMATCH"
        print(f"  {name:<24} {idx if idx is not None else '-':>4} {found:>8} {expected:>9}{flag}")
    for name in facts["classes"]:
        if name not in EUROSAT_CLASS_COUNTS:
            print(f"  {name:<24} {facts['class_to_idx'][name]:>4} {facts['counts'][name]:>8} {'-':>9}   <-- UNEXPECTED")

    if facts["problems"]:
        for problem in facts["problems"]:
            print(f"  FAIL - {problem}")
        failures.extend(facts["problems"])
    else:
        print("  OK - matches the canonical EuroSAT release")

    # ── 2. split ─────────────────────────────────────────────────────────────
    print("\n[2/4] Split")
    if failures:
        print("  SKIPPED - dataset is not intact, the split would be meaningless")
        train_loader = test_loader = None
    else:
        train_loader, test_loader = get_eurosat_loaders(
            data_dir=str(data_dir),
            batch_size=p1_cfg["batch_size"],
            test_fraction=ft_cfg["test_fraction"],
            num_samples=p1_cfg.get("num_samples"),
            seed=seed,
        )
        print(f"  train: {len(train_loader.dataset)}   test: {len(test_loader.dataset)}   "
              f"(test_fraction={ft_cfg['test_fraction']}, seed={seed})")
        print("  OK")

    # ── 3. checkpoint class manifest ─────────────────────────────────────────
    print("\n[3/4] Checkpoint class manifest")
    manifest = read_class_manifest(model_name, ckpt_dir)
    dataset_classes = classes_from_loader(test_loader) if test_loader is not None else facts["classes"]
    if manifest is None:
        print(f"  none at {class_manifest_path(model_name, ckpt_dir)}")
        print("  (this checkpoint predates manifests - see --write-manifest below)")
    elif list(manifest["classes"]) != list(dataset_classes):
        msg = (f"checkpoint was fine-tuned on {manifest['classes']}, "
               f"local dataset has {list(dataset_classes)}")
        print(f"  FAIL - {msg}")
        failures.append(msg)
    else:
        print(f"  OK - {len(manifest['classes'])} classes, same order as the local dataset")

    # ── 4. clean accuracy ────────────────────────────────────────────────────
    print("\n[4/4] Clean accuracy")
    measured = None
    ft_record = load_finetune_record(model_name, REPO_ROOT, cfg["paths"]["results_dir"])
    expected_acc = ft_record.get("clean_accuracy") if ft_record else None

    if test_loader is None:
        print("  SKIPPED - dataset is not intact")
    else:
        x_pool, y_pool = loader_to_numpy(test_loader)
        subset = make_repeated_subsets(
            x_pool, y_pool, subset_size=min(args.subset_size, len(x_pool)),
            n_repeats=1, master_seed=seed,
        )[0]

        # Same wrapper the attacks use, so this measures exactly what they'd see.
        model = load_eurosat_model(model_name, ckpt_dir, device)
        classifier = build_art_classifier(
            model=model,
            mean=tuple(ds_cfg["mean"]),
            std=tuple(ds_cfg["std"]),
            input_shape=(3, ds_cfg["image_size"], ds_cfg["image_size"]),
            num_classes=ds_cfg["num_classes"],
            device=device,
        )
        preds = np.argmax(classifier.predict(subset["x"]), axis=1)
        measured = float(np.mean(subset["y"] == preds))

        print(f"  measured: {measured*100:.2f}%  on {len(subset['y'])} images (subset seed {subset['seed']})")
        if expected_acc is None:
            print("  no fine-tuning record to compare against - cannot verify")
        else:
            print(f"  recorded: {expected_acc*100:.2f}%  at fine-tuning time")
            if measured < expected_acc - 0.10:
                msg = f"clean accuracy {measured*100:.2f}% is far below the recorded {expected_acc*100:.2f}%"
                print(f"  FAIL - {msg}")
                failures.append(msg)
            else:
                print("  OK")

    # ── manifest writing ─────────────────────────────────────────────────────
    if args.write_manifest:
        print("\n[--write-manifest]")
        if failures:
            print("  REFUSED - other checks failed, so this machine's class ordering can't be "
                  "trusted as the checkpoint's. Fix the failures above, or run this on the "
                  "machine the model was fine-tuned on.")
        elif measured is None:
            print("  REFUSED - clean accuracy could not be measured")
        else:
            path = write_class_manifest(
                model_name, ckpt_dir, list(dataset_classes),
                n_images=facts["n_images"],
                n_train=len(train_loader.dataset),
                n_test=len(test_loader.dataset),
                seed=seed,
                test_fraction=ft_cfg["test_fraction"],
                clean_accuracy=round(measured, 4),
                source="verify_environment.py (reconstructed from a verified dataset, "
                       "not written at fine-tuning time)",
            )
            print(f"  written -> {path}")
            print("  Commit this alongside the checkpoint so other machines can check against it.")

    # ── verdict ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    if failures:
        print(f"FAILED - {len(failures)} problem(s):")
        for f in failures:
            print(f"  - {f}")
        print("\nDo not run attacks on this machine until these are fixed. If the dataset is "
              "incomplete, delete and re-download it from a node with internet access:")
        print(f"    rm -rf {data_dir / 'eurosat'}")
        print(f"    python -c \"from utils.datasets import get_eurosat_loaders; "
              f"get_eurosat_loaders(data_dir='{data_dir}', download=True)\"")
        print("=" * 72)
        return 1

    print("PASSED - this machine is set up to produce valid results.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
