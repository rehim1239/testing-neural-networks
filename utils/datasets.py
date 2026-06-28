"""
utils/datasets.py
-----------------
Dataset loading helpers.

"""

from __future__ import annotations

import numpy as np
import torch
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
