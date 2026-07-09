"""
utils/repeated_sampling.py
---------------------------
Repeated sub-sampling protocol (Experimental Design §4.1).

A single measurement per configuration mixes the quantity of interest with
the sampling noise of whichever evaluation subset happened to be used. To
avoid this, every measurement is repeated over thirty independent subsets of
the evaluation data, drawn with fixed seeds derived from one master seed.

The same thirty subsets must be reused across every (model, attack, ε) cell —
that's what makes the subsets paired, which is what later significance
testing (design §4.2) relies on. Call `make_repeated_subsets` once per
dataset pool and reuse its output across every attack/ε/model loop.
"""

from __future__ import annotations

import numpy as np


def derive_subset_seeds(master_seed: int, n_repeats: int = 30) -> list[int]:
    """Deterministically derive `n_repeats` sub-sampling seeds from the master seed."""
    rng = np.random.default_rng(master_seed)
    return [int(s) for s in rng.integers(0, 2**31 - 1, size=n_repeats)]


def make_repeated_subsets(
    x: np.ndarray,
    y: np.ndarray,
    subset_size: int = 1000,
    n_repeats: int = 30,
    master_seed: int = 42,
) -> list[dict]:
    """
    Draw `n_repeats` independent random subsets of `subset_size` images
    (sampled without replacement within a subset) from (x, y).

    Returns a list of `n_repeats` dicts, each:
        {"seed": int, "indices": np.ndarray, "x": np.ndarray, "y": np.ndarray}
    """
    n_total = len(x)
    if subset_size > n_total:
        raise ValueError(
            f"subset_size ({subset_size}) exceeds the evaluation pool ({n_total})"
        )

    subsets = []
    for seed in derive_subset_seeds(master_seed, n_repeats):
        rng = np.random.default_rng(seed)
        indices = rng.choice(n_total, size=subset_size, replace=False)
        subsets.append({
            "seed": seed,
            "indices": indices,
            "x": x[indices],
            "y": y[indices],
        })
    return subsets
