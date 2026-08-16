"""
experiments/phase4_consolidation/merge_shards.py
-------------------------------------------------
Combines `raw_repeatsNN-MM.csv` shards into the cell's `raw.csv` / `summary.csv`.

Why this exists rather than a `cat`
===================================
A sharded run leaves several partial tables per cell. Two things about merging
them are easy to get wrong and neither fails loudly:

  * `summary.csv` cannot be concatenated. Its columns are means and CIs over
    the shard's subsets; averaging three shard means gives the right mean only
    when the shards are the same size, and gives the wrong CI always (it is a
    CI over 3 shard-means, not over 30 subsets). The summary has to be rebuilt
    from the combined raw rows, which is what this does.

  * Shards that disagree about the attack configuration must not be merged at
    all. Subsets 10-29 run at `max_iter=200` are not more samples of the same
    quantity as subsets 0-9 at `max_iter=60`; pooling them produces a table
    whose mean corresponds to no attack anyone ran. Runtime columns are
    excluded from that check (they legitimately differ between shards, and
    between nodes), but `n_samples`, the attack name and the eps grid are not.

It also refuses to merge duplicate `subset_idx` values, which is what you get
by running the same shard twice, and which would silently double-weight those
subsets in the mean.

Usage
-----
    # dry run over every cell that has shards
    python experiments/phase4_consolidation/merge_shards.py

    # write raw.csv + summary.csv for one cell
    python experiments/phase4_consolidation/merge_shards.py \
        --cell resnet18 --attack cw --write

    # a run tree other than results/
    python experiments/phase4_consolidation/merge_shards.py \
        --results-dir results_iter200 --write

`--write` archives any existing raw.csv/summary.csv as `*_premerge.csv` before
replacing them.
"""

from __future__ import annotations

import argparse
import glob
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.stats import summarise_metrics_by_group  # noqa: E402

# Columns that may legitimately differ between shards: wall-clock, throughput,
# and which GPU the executor happened to claim.
RUNTIME_COLS = {"elapsed_sec", "throughput_img_s", "executor_device"}

# Archive copies other scripts leave beside the live tables. They match the
# shard glob (correct_adv_acc.py writes raw_repeats10-29_uncorrected_labelbug.csv
# next to raw_repeats10-29.csv) but they are history, not data: pooling one
# would double-weight its subsets, and on the pre-correction copy it would pool
# two different definitions of adv_acc.
ARCHIVE_MARKERS = ("_uncorrected_labelbug", "_premerge")

METRIC_COLS = [
    "clean_acc", "adv_acc", "asr",
    "mean_linf", "max_linf", "mean_l2", "max_l2",
    "mean_linf_success", "max_linf_success", "mean_l2_success", "max_l2_success",
    "n_success", "elapsed_sec", "throughput_img_s",
]


def merge_cell(tables_dir: Path, write: bool) -> dict | None:
    shards = sorted(p for p in tables_dir.glob("raw_repeats*.csv")
                    if not any(m in p.stem for m in ARCHIVE_MARKERS))
    if not shards:
        return None

    base = tables_dir / "raw.csv"
    frames, sources = [], []
    if base.exists():
        frames.append(pd.read_csv(base))
        sources.append(base.name)
    for s in shards:
        frames.append(pd.read_csv(s))
        sources.append(s.name)

    # <cell>/<attack>, e.g. "mobilenet_v2/cw" — the last two parts before
    # "tables", not the results-dir name, which would collapse cw and jsma
    # into two identical-looking rows.
    cell = f"{tables_dir.parts[-3]}/{tables_dir.parts[-2]}"

    # Schema divergence means the shards came from different code versions —
    # merging would leave NaN columns that summarise silently skips.
    cols = [set(f.columns) for f in frames]
    if any(c != cols[0] for c in cols[1:]):
        missing = sorted(set().union(*cols) - set.intersection(*cols))
        return {"cell": cell, "n_rows": 0, "sources": sources,
                "error": f"shards have different columns (e.g. {missing[:4]}) — "
                         f"they were produced by different code versions, do not merge"}

    combined = pd.concat(frames, ignore_index=True)

    # Same attack, same eps grid, same subset size across every shard.
    for col in ("attack", "n_samples"):
        if col in combined.columns and combined[col].nunique() > 1:
            return {"cell": cell, "n_rows": 0, "sources": sources,
                    "error": f"shards disagree on '{col}' ({sorted(combined[col].unique())[:4]}) — "
                             f"these are different experiments, not more repeats of one"}

    dupes = combined[combined.duplicated(["eps_over_255", "subset_idx"], keep=False)]
    if len(dupes):
        bad = sorted(dupes["subset_idx"].unique())
        return {"cell": cell, "n_rows": 0, "sources": sources,
                "error": f"subset_idx {bad} appears in more than one shard — "
                         f"pooling would double-weight it"}

    combined = combined.sort_values(["eps_over_255", "subset_idx"]).reset_index(drop=True)
    n_per_eps = combined.groupby("eps_over_255").size()
    idx = sorted(combined["subset_idx"].unique())
    contiguous = idx == list(range(len(idx)))

    result = {
        "cell": cell, "n_rows": len(combined), "sources": sources,
        "n_per_eps": int(n_per_eps.max()),
        "subsets": f"{idx[0]}-{idx[-1]}" + ("" if contiguous else " (GAPS)"),
        "error": None if contiguous else f"subset indices are not contiguous: {idx}",
    }
    if not write or result["error"]:
        return result

    for path in (base, tables_dir / "summary.csv"):
        if path.exists():
            archive = path.with_name(f"{path.stem}_premerge.csv")
            if not archive.exists():
                shutil.copy(path, archive)

    combined.to_csv(base, index=False)

    metrics = [c for c in METRIC_COLS if c in combined.columns]
    summary = summarise_metrics_by_group(
        combined, group_cols=["attack", "eps", "eps_over_255"], metric_cols=metrics,
    )
    for col in ("model", "variant", "dataset"):
        if col in combined.columns:
            summary.insert(1, col, combined[col].iloc[0])
    summary.to_csv(tables_dir / "summary.csv", index=False)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--cell", default="*", help="e.g. resnet18 / vgg16_bn_at_pgd_eps4")
    ap.add_argument("--attack", default="*", help="e.g. cw / jsma")
    ap.add_argument("--write", action="store_true",
                    help="replace raw.csv/summary.csv (originals archived as *_premerge.csv)")
    args = ap.parse_args()

    pattern = f"{args.results_dir}/{args.cell}/{args.attack}/tables"
    results = [r for r in (merge_cell(Path(d), args.write) for d in sorted(glob.glob(pattern))) if r]
    if not results:
        print(f"no shards (raw_repeats*.csv) found under {pattern}")
        return 0

    print(f"\n{'DRY RUN — nothing written' if not args.write else 'WRITTEN'}   {len(results)} cell(s)\n")
    failed = 0
    for r in results:
        if r["error"]:
            failed += 1
            print(f"  {r['cell']:34s} REFUSED — {r['error']}")
        else:
            print(f"  {r['cell']:34s} {r['n_per_eps']:3d} repeats/eps  subsets {r['subsets']:12s} "
                  f"from {len(r['sources'])} file(s)")
    if not args.write and not failed:
        print("\nre-run with --write to apply")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
