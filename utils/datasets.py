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
) -> tuple[DataLoader, DataLoader]:
   
    train_transform = _EUROSAT_TRAIN_TRANSFORM if augment_train else _EUROSAT_EVAL_TRANSFORM

    # Two dataset instances (different transforms) over the same fixed split.
    train_full = datasets.EuroSAT(root=data_dir, download=True, transform=train_transform)
    test_full  = datasets.EuroSAT(root=data_dir, download=True, transform=_EUROSAT_EVAL_TRANSFORM)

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
