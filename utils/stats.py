"""
utils/stats.py
----------------
Turns repeated per-subset measurements into a point estimate with a stated
degree of uncertainty (Experimental Design §4.1).

Each headline metric is measured on thirty subsets (see
utils/repeated_sampling.py). `summarise_repeats` collapses those thirty
values into a mean, a sample standard deviation, and a 95% confidence
interval — from the Student-t distribution when the values are consistent
with normality, or from a percentile bootstrap otherwise.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats


def summarise_repeats(values: list[float] | np.ndarray, confidence: float = 0.95) -> dict:
    """
    Aggregate `n_repeats` per-subset values of one metric into a point
    estimate with uncertainty.

    Normality is screened with Shapiro-Wilk (alpha=0.05): when it is not
    rejected, the interval comes from the Student-t distribution; otherwise
    a percentile bootstrap is used.

    Returns a dict with keys: mean, std, ci_low, ci_high, ci_method, n_repeats.
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0

    if n <= 1:
        return {
            "mean": mean, "std": std,
            "ci_low": mean, "ci_high": mean,
            "ci_method": "n/a", "n_repeats": n,
        }

    method = "t"
    p_normal = 1.0
    if n >= 3 and std > 0:
        try:
            _, p_normal = sp_stats.shapiro(arr)
        except ValueError:
            p_normal = 1.0

    if std == 0.0:
        ci_low, ci_high = mean, mean
    elif p_normal < 0.05:
        method = "bootstrap"
        ci_low, ci_high = _bootstrap_ci(arr, confidence=confidence)
    else:
        sem = std / np.sqrt(n)
        t_crit = sp_stats.t.ppf(1 - (1 - confidence) / 2, df=n - 1)
        ci_low, ci_high = mean - t_crit * sem, mean + t_crit * sem

    return {
        "mean": mean,
        "std": std,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_method": method,
        "n_repeats": n,
    }


def _bootstrap_ci(
    arr: np.ndarray,
    confidence: float = 0.95,
    n_boot: int = 10000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of `arr`."""
    rng = np.random.default_rng(seed)
    n = len(arr)
    boot_means = rng.choice(arr, size=(n_boot, n), replace=True).mean(axis=1)
    alpha = 1 - confidence
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def summarise_metrics_by_group(
    df,
    group_cols: list[str],
    metric_cols: list[str],
    confidence: float = 0.95,
):
    """
    Group a raw per-subset results DataFrame by `group_cols` (e.g.
    ["attack", "eps"]) and apply `summarise_repeats` to each of `metric_cols`.

    Returns a DataFrame with one row per group and, for every metric `m`,
    columns `m_mean`, `m_std`, `m_ci_low`, `m_ci_high`, `m_ci_method`, plus
    `n_repeats`.
    """
    import pandas as pd

    rows = []
    for group_key, group_df in df.groupby(group_cols, sort=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = dict(zip(group_cols, group_key))
        n_repeats = None
        for metric in metric_cols:
            stats_dict = summarise_repeats(group_df[metric].to_numpy(), confidence=confidence)
            n_repeats = stats_dict["n_repeats"]
            row[f"{metric}_mean"] = stats_dict["mean"]
            row[f"{metric}_std"] = stats_dict["std"]
            row[f"{metric}_ci_low"] = stats_dict["ci_low"]
            row[f"{metric}_ci_high"] = stats_dict["ci_high"]
            row[f"{metric}_ci_method"] = stats_dict["ci_method"]
        row["n_repeats"] = n_repeats
        rows.append(row)
    return pd.DataFrame(rows)
