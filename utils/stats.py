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

The second half of the module answers the follow-up question: given two
configurations measured on the *same* thirty subsets, is the gap between them
real, and how large is it? `paired_comparison` reports both a significance test
and an effect size, `holm_adjust` controls the family-wise error rate across a
set of such comparisons, and `friedman_omnibus` tests three or more
configurations at once before any pairwise testing begins.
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


# ── Paired comparisons between two configurations ───────────────────────────
#
# Every configuration in Phase 1 is measured on the same thirty subsets, drawn
# from the same master seed (utils/repeated_sampling.derive_subset_seeds). That
# pairing is the whole point: subset-to-subset difficulty varies far more than
# the gap between two attacks does, so an unpaired test would drown the effect
# in variance that a paired test differences away. It also imposes a hard
# precondition — the two arrays must be aligned subset-for-subset, which
# `paired_comparison` cannot verify and the caller must guarantee.


def paired_comparison(
    x: list[float] | np.ndarray,
    y: list[float] | np.ndarray,
    label: str = "",
    scale: float = 1.0,
    confidence: float = 0.95,
) -> dict:
    """
    Compare two configurations measured on the same subsets, in the direction
    x - y (positive means x scored higher).

    Reports a parametric and a non-parametric test side by side rather than
    choosing between them: with n=30 the t-test is the more powerful, but its
    normality assumption is on the *differences*, and accuracy differences near
    a floor of 0 are visibly skewed. Where the two disagree, the Wilcoxon
    result is the one to quote. Effect sizes are reported alongside because at
    n=30 a p-value mostly reflects how tight the pairing is, not how large the
    effect is — `cohen_dz` is what says whether the gap matters.

    Args:
        x, y:   per-subset values, aligned subset-for-subset.
        label:  human-readable name for the comparison, copied to the output.
        scale:  multiplier applied to the differences before reporting, so a
                proportion metric can be stated in percentage points
                (scale=100). Test statistics and effect sizes are
                scale-invariant; only mean_diff and its CI move.
        confidence: level for the CI on the mean difference.

    Returns:
        A dict with keys: comparison, n, mean_diff, ci_low, ci_high, t, df,
        p_ttest, W, p_wilcoxon, cohen_dz, hedges_gz, rank_biserial,
        prob_superiority.

    Raises:
        ValueError: if the two arrays differ in length or hold fewer than two
        pairs.
    """
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(
            f"paired_comparison({label!r}) needs equal-length arrays, got "
            f"{a.shape} and {b.shape} — the two configurations were not measured "
            f"on the same subsets."
        )
    if a.size < 2:
        raise ValueError(f"paired_comparison({label!r}) needs at least 2 pairs, got {a.size}.")

    diff = (a - b) * scale
    n = int(diff.size)
    mean_diff = float(diff.mean())
    sd_diff = float(diff.std(ddof=1))

    # Student-t CI on the mean difference.
    if sd_diff > 0:
        sem = sd_diff / np.sqrt(n)
        t_crit = sp_stats.t.ppf(1 - (1 - confidence) / 2, df=n - 1)
        ci_low, ci_high = mean_diff - t_crit * sem, mean_diff + t_crit * sem
    else:
        ci_low = ci_high = mean_diff

    # Paired t-test. Degenerate when every difference is identical (sd = 0),
    # which scipy reports as nan rather than raising.
    if sd_diff > 0:
        t_stat, p_t = sp_stats.ttest_rel(a, b)
    else:
        t_stat, p_t = (np.inf if mean_diff != 0 else np.nan), (0.0 if mean_diff != 0 else 1.0)

    # Wilcoxon signed-rank. It discards zero differences, so it is undefined
    # when the two configurations agree exactly on every subset.
    nonzero = diff[diff != 0]
    if nonzero.size == 0:
        w_stat, p_w, rank_biserial = np.nan, 1.0, 0.0
    else:
        res = sp_stats.wilcoxon(a, b)
        w_stat, p_w = float(res.statistic), float(res.pvalue)
        # Rank-biserial correlation: the signed-rank sums normalised to [-1, 1].
        # +1 means x beat y on every subset by the largest margins available.
        ranks = sp_stats.rankdata(np.abs(nonzero))
        w_pos = float(ranks[nonzero > 0].sum())
        w_neg = float(ranks[nonzero < 0].sum())
        rank_biserial = (w_pos - w_neg) / (w_pos + w_neg)

    # Cohen's d for paired samples: mean difference in units of its own SD.
    # Hedges' correction removes the small-sample upward bias (~2.6% at n=30).
    #
    # `sd_diff` is returned alongside because dz is only interpretable when the
    # differences actually vary. Comparing a norm-bounded attack against itself
    # at two budgets, for instance, differences two near-deterministic
    # quantities: sd collapses towards 0 and dz runs into the thousands without
    # the effect being any more meaningful than one with dz = 5. Read the two
    # together, and quote mean_diff and its CI when sd_diff is negligible.
    cohen_dz = mean_diff / sd_diff if sd_diff > 0 else np.nan
    hedges_gz = cohen_dz * (1 - 3 / (4 * n - 5)) if sd_diff > 0 else np.nan

    # Probability of superiority: how often x wins outright, ties split.
    prob_superiority = float((diff > 0).sum() + 0.5 * (diff == 0).sum()) / n

    return {
        "comparison":       label,
        "n":                n,
        "mean_diff":        mean_diff,
        "sd_diff":          sd_diff,
        "ci_low":           float(ci_low),
        "ci_high":          float(ci_high),
        "t":                float(t_stat),
        "df":               n - 1,
        "p_ttest":          float(p_t),
        "W":                w_stat,
        "p_wilcoxon":       float(p_w),
        "cohen_dz":         float(cohen_dz),
        "hedges_gz":        float(hedges_gz),
        "rank_biserial":    float(rank_biserial),
        "prob_superiority": prob_superiority,
    }


def holm_adjust(pvalues: list[float] | np.ndarray) -> np.ndarray:
    """
    Holm-Bonferroni step-down adjustment, returning adjusted p-values in the
    input order.

    Holm rather than plain Bonferroni because it is uniformly more powerful at
    the same family-wise error rate, and it needs no independence assumption —
    which matters here, since comparisons sharing a configuration (every
    "X vs I-FGSM" row, say) are strongly correlated.

    Apply it within a family of related comparisons, not across the whole
    results file: pooling unrelated families only costs power.
    """
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = (m - rank) * p[idx]
        running_max = max(running_max, value)   # enforce monotonicity
        adjusted[idx] = min(running_max, 1.0)
    return adjusted


def friedman_omnibus(columns: dict[str, list[float] | np.ndarray]) -> dict:
    """
    Friedman test across three or more configurations measured on the same
    subsets — the non-parametric repeated-measures ANOVA.

    Run this before pairwise testing: a significant omnibus result is what
    licenses looking at the individual pairs. `columns` maps configuration name
    to its per-subset values, all the same length and aligned.

    Also returns Kendall's W, the omnibus effect size (chi2 / (n(k-1))). It
    reads as agreement between subsets on how to rank the configurations: 1.0
    means every subset produced the identical ordering.

    Raises:
        ValueError: with fewer than three configurations, or on ragged input.
    """
    names = list(columns)
    if len(names) < 3:
        raise ValueError(
            f"friedman_omnibus needs at least 3 configurations, got {len(names)}: {names}. "
            f"Use paired_comparison for two."
        )
    arrays = [np.asarray(columns[name], dtype=np.float64) for name in names]
    lengths = {a.size for a in arrays}
    if len(lengths) != 1:
        raise ValueError(
            f"friedman_omnibus got ragged input {dict(zip(names, (a.size for a in arrays)))} — "
            f"all configurations must be measured on the same subsets."
        )

    chi2, p = sp_stats.friedmanchisquare(*arrays)
    n, k = arrays[0].size, len(names)
    return {
        "configurations": ", ".join(names),
        "k":              k,
        "n":              int(n),
        "friedman_chi2":  float(chi2),
        "df":             k - 1,
        "p":              float(p),
        "kendalls_W":     float(chi2) / (n * (k - 1)),
    }
