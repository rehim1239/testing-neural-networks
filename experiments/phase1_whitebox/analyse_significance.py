"""
Phase 1 significance and effect-size tables.

Reads the per-subset raw.csv that every attack run writes and turns the thirty
paired measurements into the statistics the write-up quotes: omnibus tests
across configurations, then pairwise comparisons with effect sizes and a
Holm-corrected family-wise error rate.

Every attack in Phase 1 is measured on the same thirty subsets, drawn from the
same master seed, so all comparisons here are paired subset-for-subset. The
script verifies that before computing anything — if two attacks were run with
different seeds the pairing is void and the output would be quietly wrong, so
that case aborts rather than falling back to an unpaired test.

Three families of comparison are produced, each Holm-corrected on its own
(pooling unrelated families only costs power):

  budget   - within one bounded attack, does raising eps help?
  attack   - at a fixed eps, do the bounded attacks differ?
  minimal  - the unbounded attacks (C&W, JSMA), which have no eps and so are
             compared on the size of the perturbation they need rather than on
             a shared budget.

A caveat when reading the --metric mean_l2 output: a norm-bounded attack's L2
norm is fixed almost entirely by its eps, so those differences barely vary
across subsets, sd_diff collapses, and cohen_dz runs into the thousands without
meaning anything. The sd_diff column is in the table so this is visible; where
it is negligible, quote mean_diff and its CI instead. The mean_l2 rows that do
carry an interpretable effect size are the ones in the `minimal` family, where
C&W's and JSMA's perturbation sizes genuinely vary from subset to subset.

Usage
-----
    python experiments/phase1_whitebox/analyse_significance.py
    python experiments/phase1_whitebox/analyse_significance.py --model vgg16_bn
    python experiments/phase1_whitebox/analyse_significance.py --metric asr

Writes results/tables/phase1_significance_effectsizes[_omnibus].csv, suffixed
with the model name for anything other than the default resnet18.
"""

from __future__ import annotations

import argparse
import logging
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

# ── repo root on sys.path ────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.datasets import EUROSAT_TOTAL_IMAGES
from utils.sanity import load_finetune_record
from utils.stats import friedman_omnibus, holm_adjust, paired_comparison

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("analyse_significance")

# Attacks that sweep an epsilon budget, in increasing order of strength. The
# ordering is what makes the pairwise "is the stronger attack actually
# stronger?" comparisons read in a consistent direction.
BOUNDED_ATTACKS = ["fgsm", "ifgsm", "pgd"]

# Attacks with no epsilon: they minimise the perturbation instead of capping
# it, so they appear in raw.csv as a single row with eps_over_255 = 0.
UNBOUNDED_ATTACKS = ["cw", "jsma"]

DISPLAY = {"fgsm": "FGSM", "ifgsm": "I-FGSM", "pgd": "PGD", "cw": "C&W", "jsma": "JSMA"}

# Metrics stated in percentage points rather than as raw proportions.
PROPORTION_METRICS = {"clean_acc", "adv_acc", "asr"}


def check_dataset_provenance(model: str, results_dir: Path, allow_partial: bool) -> None:
    """
    Refuse to publish statistics computed on a truncated copy of EuroSAT.

    A model fine-tuned against fewer than the canonical 27 000 images was
    trained on a renumbered class set — a different classification problem
    whose numbers cannot be compared with anything else. That is not
    hypothetical: vgg16_bn and mobilenet_v2 were both fine-tuned against an
    18 193-image copy, and their attack results look perfectly healthy
    (clean_acc ~0.99) while describing 8 classes rather than 10.

    Nothing downstream can detect this, so it is checked here from the record
    fine-tuning wrote, before any statistics are produced.
    """
    record = load_finetune_record(model, REPO_ROOT, results_dir)
    if record is None:
        log.warning(
            f"no fine-tune record for {model} — cannot confirm it was trained on the full "
            f"{EUROSAT_TOTAL_IMAGES}-image dataset. Proceeding, but verify before quoting."
        )
        return

    n_train, n_test = record.get("n_train"), record.get("n_test")
    if n_train is None or n_test is None:
        return
    total = n_train + n_test
    if total == EUROSAT_TOTAL_IMAGES:
        return

    message = (
        f"{model} was fine-tuned on {total} images ({n_train} train + {n_test} test), not the "
        f"canonical {EUROSAT_TOTAL_IMAGES}. Its class indices come from a truncated directory "
        f"listing, so its accuracies describe a different label set and must not be compared "
        f"with results from the full dataset.\n"
        f"Re-run: python experiments/phase1_whitebox/verify_environment.py, then re-fine-tune "
        f"and re-attack this backbone.\n"
        f"Pass --allow-partial-dataset only to inspect the broken numbers deliberately."
    )
    if not allow_partial:
        raise SystemExit(message)
    log.warning(message)


def load_per_subset(results_dir: Path, model: str) -> dict[tuple[str, int], pd.DataFrame]:
    """
    Load every attack's raw.csv for `model`, keyed by (attack, eps_over_255).

    Each value is sorted by subset_idx so that positionally-aligned rows across
    two configurations refer to the same subset.
    """
    configs: dict[tuple[str, int], pd.DataFrame] = {}
    for attack in BOUNDED_ATTACKS + UNBOUNDED_ATTACKS:
        path = results_dir / model / attack / "tables" / "raw.csv"
        if not path.exists():
            log.warning(f"no results for {model}/{attack} ({path}) — skipping")
            continue
        df = pd.read_csv(path)
        for eps, group in df.groupby("eps_over_255"):
            configs[(attack, int(eps))] = group.sort_values("subset_idx").reset_index(drop=True)
        log.info(f"loaded {model}/{attack}: {len(df)} rows, eps {sorted(df.eps_over_255.unique())}")
    if not configs:
        raise SystemExit(f"No raw.csv found under {results_dir / model} — nothing to analyse.")
    return configs


def check_pairing(configs: dict[tuple[str, int], pd.DataFrame]) -> None:
    """
    Every configuration must have been measured on the same subsets, in the
    same order. Anything else voids the pairing that all of these tests assume.
    """
    reference_key, reference = next(iter(configs.items()))
    ref_seeds = reference["subset_seed"].tolist()
    for key, df in configs.items():
        seeds = df["subset_seed"].tolist()
        if seeds != ref_seeds:
            raise SystemExit(
                f"Subset seeds differ between {reference_key} and {key}: these runs did not use "
                f"the same subsets, so they cannot be compared pairwise.\n"
                f"  {reference_key}: {len(ref_seeds)} subsets, first={ref_seeds[:2]}\n"
                f"  {key}: {len(seeds)} subsets, first={seeds[:2]}\n"
                f"Re-run the odd one out with the same --n_repeats and master seed."
            )
    log.info(f"pairing verified: {len(configs)} configurations on {len(ref_seeds)} common subsets")


def label(attack: str, eps: int) -> str:
    """Human-readable configuration name, omitting eps for unbounded attacks."""
    return DISPLAY[attack] if attack in UNBOUNDED_ATTACKS else f"{DISPLAY[attack]} @ eps={eps}/255"


def build_comparisons(
    configs: dict[tuple[str, int], pd.DataFrame], metric: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build the pairwise and omnibus tables for `metric`.

    Returns (pairwise, omnibus) DataFrames. Both carry a `family` column; Holm
    adjustment is applied within each family of the pairwise table.
    """
    scale = 100.0 if metric in PROPORTION_METRICS else 1.0
    unit = "pp" if metric in PROPORTION_METRICS else metric

    def values(attack: str, eps: int):
        return configs[(attack, eps)][metric].to_numpy()

    present_bounded = [a for a in BOUNDED_ATTACKS if any(k[0] == a for k in configs)]
    present_unbounded = [a for a in UNBOUNDED_ATTACKS if any(k[0] == a for k in configs)]
    eps_levels = sorted({eps for attack, eps in configs if attack in present_bounded})

    pairwise: list[dict] = []
    omnibus: list[dict] = []

    # ── family "budget": the eps ladder within each bounded attack ──────────
    # Adjacent rungs only. Comparing 2/255 against 16/255 directly would be a
    # foregone conclusion; the question worth testing is whether each doubling
    # still buys anything, which is where I-FGSM and PGD saturate.
    for attack in present_bounded:
        for lo, hi in zip(eps_levels, eps_levels[1:]):
            row = paired_comparison(
                values(attack, lo), values(attack, hi),
                label=f"{DISPLAY[attack]}: eps {lo} vs {hi}/255 ({metric})",
                scale=scale,
            )
            pairwise.append({**row, "family": "budget", "metric": metric, "unit": unit})
        if len(eps_levels) >= 3:
            omnibus.append({
                **friedman_omnibus({f"{lo}/255": values(attack, lo) for lo in eps_levels}),
                "family": "budget", "metric": metric, "scope": DISPLAY[attack],
            })

    # ── family "attack": bounded attacks against each other at fixed eps ────
    for eps in eps_levels:
        for a, b in combinations(present_bounded, 2):
            row = paired_comparison(
                values(a, eps), values(b, eps),
                label=f"{DISPLAY[a]} vs {DISPLAY[b]} @ eps={eps}/255 ({metric})",
                scale=scale,
            )
            pairwise.append({**row, "family": "attack", "metric": metric, "unit": unit})
        if len(present_bounded) >= 3:
            omnibus.append({
                **friedman_omnibus({DISPLAY[a]: values(a, eps) for a in present_bounded}),
                "family": "attack", "metric": metric, "scope": f"eps={eps}/255",
            })

    # ── family "minimal": the unbounded attacks ─────────────────────────────
    # C&W and JSMA cap nothing, so they always succeed and their ASR carries no
    # information. What distinguishes them is the perturbation they need, so
    # they are compared against the *tightest* bounded budget — the one whose
    # perturbation size they are closest to competing with.
    if present_unbounded:
        tightest = eps_levels[0] if eps_levels else None
        for a, b in combinations(present_unbounded, 2):
            row = paired_comparison(
                values(a, 0), values(b, 0),
                label=f"{DISPLAY[a]} vs {DISPLAY[b]} ({metric})",
                scale=scale,
            )
            pairwise.append({**row, "family": "minimal", "metric": metric, "unit": unit})
        if tightest is not None:
            for u in present_unbounded:
                for a in present_bounded:
                    row = paired_comparison(
                        values(u, 0), values(a, tightest),
                        label=f"{DISPLAY[u]} vs {DISPLAY[a]} @ eps={tightest}/255 ({metric})",
                        scale=scale,
                    )
                    pairwise.append({**row, "family": "minimal", "metric": metric, "unit": unit})
            if len(present_unbounded) + len(present_bounded) >= 3:
                cols = {DISPLAY[u]: values(u, 0) for u in present_unbounded}
                cols.update({label(a, tightest): values(a, tightest) for a in present_bounded})
                omnibus.append({
                    **friedman_omnibus(cols),
                    "family": "minimal", "metric": metric, "scope": f"unbounded vs eps={tightest}/255",
                })

    pairwise_df = pd.DataFrame(pairwise)
    # Holm within family, not across the whole file.
    pairwise_df["p_holm_adj"] = pairwise_df.groupby("family")["p_ttest"].transform(
        lambda p: holm_adjust(p.to_numpy())
    )
    pairwise_df["p_holm_adj_wilcoxon"] = pairwise_df.groupby("family")["p_wilcoxon"].transform(
        lambda p: holm_adjust(p.to_numpy())
    )

    columns = [
        "family", "comparison", "metric", "unit", "n",
        "mean_diff", "sd_diff", "ci_low", "ci_high",
        "t", "df", "p_ttest", "p_holm_adj",
        "W", "p_wilcoxon", "p_holm_adj_wilcoxon",
        "cohen_dz", "hedges_gz", "rank_biserial", "prob_superiority",
    ]
    omnibus_df = pd.DataFrame(omnibus)
    if not omnibus_df.empty:
        omnibus_df = omnibus_df[
            ["family", "scope", "metric", "configurations", "k", "n",
             "friedman_chi2", "df", "p", "kendalls_W"]
        ]
    return pairwise_df[columns], omnibus_df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="resnet18", help="backbone whose results to analyse")
    parser.add_argument("--metric", default="adv_acc",
                        help="metric to compare (adv_acc, asr, mean_l2, mean_linf, ...)")
    parser.add_argument("--results-dir", default="results", type=Path)
    parser.add_argument("--out-dir", default=None, type=Path,
                        help="defaults to <results-dir>/tables")
    parser.add_argument("--allow-partial-dataset", action="store_true",
                        help="analyse a backbone fine-tuned on a truncated EuroSAT copy anyway")
    args = parser.parse_args()

    out_dir = args.out_dir or args.results_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    check_dataset_provenance(args.model, args.results_dir, args.allow_partial_dataset)
    configs = load_per_subset(args.results_dir, args.model)
    check_pairing(configs)

    missing = [k for k, df in configs.items() if args.metric not in df.columns]
    if missing:
        raise SystemExit(f"metric {args.metric!r} missing from {missing} — check the column name.")

    pairwise, omnibus = build_comparisons(configs, args.metric)

    # Only the default configuration keeps the bare filename, so re-running for
    # another model or metric can never silently overwrite the headline tables.
    parts = [args.model] if args.model != "resnet18" else []
    if args.metric != "adv_acc":
        parts.append(args.metric)
    suffix = ("_" + "_".join(parts)) if parts else ""

    pairwise_path = out_dir / f"phase1_significance_effectsizes{suffix}.csv"
    omnibus_path = out_dir / f"phase1_significance_effectsizes_omnibus{suffix}.csv"
    pairwise.to_csv(pairwise_path, index=False)
    omnibus.to_csv(omnibus_path, index=False)

    log.info(f"wrote {len(pairwise)} pairwise comparisons -> {pairwise_path}")
    log.info(f"wrote {len(omnibus)} omnibus tests       -> {omnibus_path}")

    with pd.option_context("display.width", 200, "display.max_colwidth", 44):
        print("\n" + pairwise[
            ["family", "comparison", "n", "mean_diff", "sd_diff", "cohen_dz",
             "p_holm_adj", "prob_superiority"]
        ].to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
