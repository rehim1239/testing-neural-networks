"""
utils/datasets.py
-----------------
Dataset loading helpers.

"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# ── CIFAR-10 ────────────────────────────────────────────────────────────────

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2023, 0.1994, 0.2010)

# Raw transform: tensor only, no normalisation.
_CIFAR10_TRANSFORM = transforms.Compose([transforms.ToTensor()])


def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_samples: int | None = None,
    num_workers: int = 2,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:

    train_ds = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=_CIFAR10_TRANSFORM
    )
    test_ds = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=_CIFAR10_TRANSFORM
    )

    if num_samples is not None and num_samples < len(test_ds):
        rng = torch.Generator().manual_seed(seed)
        indices = torch.randperm(len(test_ds), generator=rng)[:num_samples].tolist()
        test_ds = Subset(test_ds, indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader



# ── EuroSAT ─────────────────────────────────────────────────────────────────

EUROSAT_MEAN = (0.3444, 0.3803, 0.4078)
EUROSAT_STD  = (0.2028, 0.1370, 0.1152)

# Canonical EuroSAT class list, in the alphabetical order ImageFolder assigns
# indices in. This is the single source of truth for the mapping between a
# label integer and a class — utils/visualization.py re-exports it for figure
# labels, and verify_eurosat_dataset() checks the on-disk dataset against it.
#
# It matters because a checkpoint's output indices are fixed at fine-tuning
# time by whatever ordering ImageFolder saw *then*. If a machine's copy of
# EuroSAT is missing a class directory, every later class silently shifts down
# an index, and a model trained elsewhere scores ~0% instead of ~95% — with no
# error anywhere. That's not hypothetical: a truncated copy on Stanage (missing
# AnnualCrop and Forest entirely, 193/3000 HerbaceousVegetation) shifted every
# label by -2 and produced a whole run of clean_acc=0.0, asr=0.0 results.
EUROSAT_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
]

# Published per-class image counts of the EuroSAT RGB release (27 000 total).
EUROSAT_CLASS_COUNTS = {
    "AnnualCrop":           3000,
    "Forest":               3000,
    "HerbaceousVegetation": 3000,
    "Highway":              2500,
    "Industrial":           2500,
    "Pasture":              2000,
    "PermanentCrop":        2500,
    "Residential":          3000,
    "River":                2500,
    "SeaLake":              3000,
}
EUROSAT_TOTAL_IMAGES = sum(EUROSAT_CLASS_COUNTS.values())  # 27 000


class EuroSATDatasetError(RuntimeError):
    """Raised when the on-disk EuroSAT copy doesn't match the canonical release."""


def verify_eurosat_dataset(ds, strict: bool = True) -> dict:
    """
    Check a constructed `torchvision.datasets.EuroSAT` against the canonical
    class list and per-class counts.

    `datasets.EuroSAT` subclasses ImageFolder, so `.root`, `.classes`,
    `.class_to_idx` and `.targets` are all available here.

    Args:
        ds:     the dataset to check.
        strict: raise `EuroSATDatasetError` on any discrepancy. Pass False to
                collect and return the findings instead (used by
                experiments/phase1_whitebox/verify_environment.py, which wants
                to report every problem rather than die on the first).

    Returns:
        A dict of observed facts: root, classes, class_to_idx, counts (per
        class name), n_images, and `problems` (list of human-readable strings,
        empty when the dataset is intact).
    """
    counts_by_idx = np.bincount(np.asarray(ds.targets, dtype=int), minlength=len(ds.classes))
    counts = {name: int(counts_by_idx[i]) for i, name in enumerate(ds.classes)}

    problems: list[str] = []

    if list(ds.classes) != EUROSAT_CLASSES:
        missing = [c for c in EUROSAT_CLASSES if c not in ds.classes]
        unexpected = [c for c in ds.classes if c not in EUROSAT_CLASSES]
        problems.append(
            f"class list mismatch: found {len(ds.classes)} classes {list(ds.classes)}, "
            f"expected {len(EUROSAT_CLASSES)} {EUROSAT_CLASSES}"
        )
        if missing:
            problems.append(f"missing class director{'y' if len(missing) == 1 else 'ies'}: {missing}")
        if unexpected:
            problems.append(f"unexpected class director{'y' if len(unexpected) == 1 else 'ies'}: {unexpected}")

    short = {
        name: (counts[name], EUROSAT_CLASS_COUNTS[name])
        for name in ds.classes
        if name in EUROSAT_CLASS_COUNTS and counts[name] != EUROSAT_CLASS_COUNTS[name]
    }
    if short:
        problems.append(
            "incomplete class director" + ("y" if len(short) == 1 else "ies") + ": "
            + ", ".join(f"{n} has {a}/{e} images" for n, (a, e) in short.items())
        )

    n_images = int(counts_by_idx.sum())
    if n_images != EUROSAT_TOTAL_IMAGES:
        problems.append(f"total image count is {n_images}, expected {EUROSAT_TOTAL_IMAGES}")

    facts = {
        "root":         str(getattr(ds, "root", "?")),
        "classes":      list(ds.classes),
        "class_to_idx": dict(ds.class_to_idx),
        "counts":       counts,
        "n_images":     n_images,
        "problems":     problems,
    }

    if problems and strict:
        raise EuroSATDatasetError(
            f"The EuroSAT copy at {facts['root']} is not the canonical release:\n  - "
            + "\n  - ".join(problems)
            + "\n\nClass indices come from directory order, so a missing or partial class "
              "directory silently renumbers every class after it — a model fine-tuned against "
              "the full dataset will then score ~0% here instead of ~95%. Delete the tree and "
              "re-download it (on a machine with internet access — cluster compute nodes "
              "usually have none):\n"
              "    rm -rf <data_dir>/eurosat\n"
              "    python -c \"from utils.datasets import get_eurosat_loaders; "
              "get_eurosat_loaders(data_dir='<data_dir>', download=True)\"\n"
              "Then re-check with: python experiments/phase1_whitebox/verify_environment.py"
        )
    return facts

# Raw transform: tensor only, no normalisation — matches the CIFAR-10 convention
# so every perturbation budget is expressed in the same [0, 1] pixel space.
_EUROSAT_EVAL_TRANSFORM = transforms.Compose([transforms.ToTensor()])

# Fine-tuning-time augmentation. EuroSAT tiles have no canonical "up" (satellite
# nadir view), so flips and 90-degree rotations are label-preserving.
_EUROSAT_TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(90),
    transforms.ToTensor(),
])


def _eurosat_stratified_split(
    targets: np.ndarray, test_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    EuroSAT ships with no train/test split, so one is fixed here with a
    recorded seed and reused across every experiment (design §3.2).
    """
    indices = np.arange(len(targets))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_fraction,
        stratify=targets,
        random_state=seed,
    )
    return train_idx, test_idx


def get_eurosat_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    test_fraction: float = 0.2,
    num_samples: int | None = None,
    num_workers: int = 2,
    seed: int = 42,
    augment_train: bool = False,
    verify: bool = True,
    download: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """
    `download` defaults to False because this is called concurrently: every
    Spark worker process in run_eurosat_fgsm_spark.py builds its own loaders,
    and torchvision only checks that the target directory exists, not that it
    is complete — so a worker arriving mid-extraction accepts a partial tree
    and carries on. That race is the most likely origin of the truncated
    18 193-image copy (missing AnnualCrop and Forest, 193/3000
    HerbaceousVegetation) that made a Colab-trained checkpoint score 0%.

    `verify` catches such a copy after the fact; keeping `download` off is
    what stops one being created. Fetch the data once, on its own:

        python -c "from utils.datasets import get_eurosat_loaders; \\
                   get_eurosat_loaders(data_dir='./data', download=True)"
    """
    train_transform = _EUROSAT_TRAIN_TRANSFORM if augment_train else _EUROSAT_EVAL_TRANSFORM

    # Two dataset instances (different transforms) over the same fixed split.
    # Only the first may download — passing download=True to both invites the
    # very race this defaults off.
    train_full = datasets.EuroSAT(root=data_dir, download=download, transform=train_transform)
    test_full  = datasets.EuroSAT(root=data_dir, download=False, transform=_EUROSAT_EVAL_TRANSFORM)

    # Fail here rather than 6 GPU-hours into an attack sweep — a truncated copy
    # renumbers the classes and every downstream metric silently becomes noise.
    # `verify=False` is for deliberately inspecting a known-broken copy.
    if verify:
        verify_eurosat_dataset(train_full, strict=True)

    targets = np.array(train_full.targets)
    train_idx, test_idx = _eurosat_stratified_split(targets, test_fraction, seed)

    train_ds = Subset(train_full, train_idx)
    test_ds  = Subset(test_full, test_idx)

    if num_samples is not None and num_samples < len(test_ds):
        rng = torch.Generator().manual_seed(seed)
        sel = torch.randperm(len(test_ds), generator=rng)[:num_samples].tolist()
        test_ds = Subset(test_ds, sel)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def get_eurosat_train_val_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    test_fraction: float = 0.2,
    robust_val_fraction: float = 0.1,
    num_workers: int = 2,
    seed: int = 42,
    augment_train: bool = False,
    verify: bool = True,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    The canonical EuroSAT split plus a robust-validation split for
    adversarial-training checkpoint selection (design: phase-2 plan §4.3).

    Reproduces exactly the same train/test partition as get_eurosat_loaders
    (same `_eurosat_stratified_split`, same seed), then carves a stratified
    `robust_val_fraction` out of the *training* indices. The test partition is
    identical to the one every attack sweep evaluates on and is never used for
    training or checkpoint selection — otherwise selection would leak into
    every number downstream.

    Returns:
        (train_loader, robust_val_loader, test_loader). The robust-val loader
        uses the eval transform (no augmentation) and no shuffling.
    """
    train_transform = _EUROSAT_TRAIN_TRANSFORM if augment_train else _EUROSAT_EVAL_TRANSFORM

    train_full = datasets.EuroSAT(root=data_dir, download=False, transform=train_transform)
    eval_full  = datasets.EuroSAT(root=data_dir, download=False, transform=_EUROSAT_EVAL_TRANSFORM)

    if verify:
        verify_eurosat_dataset(train_full, strict=True)

    targets = np.array(train_full.targets)
    train_idx, test_idx = _eurosat_stratified_split(targets, test_fraction, seed)

    sub_train_idx, robust_val_idx = train_test_split(
        train_idx,
        test_size=robust_val_fraction,
        stratify=targets[train_idx],
        random_state=seed,
    )

    # The whole point of this function — fail loudly rather than leak.
    assert not (set(robust_val_idx) & set(test_idx)), "robust-val split overlaps the test partition"
    assert not (set(sub_train_idx) & set(robust_val_idx)), "train split overlaps the robust-val split"

    train_loader = DataLoader(
        Subset(train_full, sub_train_idx),
        batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True,
    )
    robust_val_loader = DataLoader(
        Subset(eval_full, robust_val_idx),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        Subset(eval_full, test_idx),
        batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True,
    )
    return train_loader, robust_val_loader, test_loader


def classes_from_loader(loader: DataLoader) -> list[str]:
    """
    Recover the underlying dataset's class list from a DataLoader, unwrapping
    however many `Subset` layers the split / num_samples options added.
    """
    ds = loader.dataset
    while not hasattr(ds, "classes"):
        ds = ds.dataset
    return list(ds.classes)


def loader_to_numpy(loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    """
    Collect all batches from a DataLoader into two numpy arrays.

    Returns:
        x: float32 array of shape (N, C, H, W) in [0, 1]
        y: int64 array of shape (N,)
    """
    xs, ys = [], []
    for x_batch, y_batch in loader:
        xs.append(x_batch.numpy())
        ys.append(y_batch.numpy())
    return np.concatenate(xs, axis=0).astype(np.float32), np.concatenate(ys, axis=0)
