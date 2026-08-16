"""
experiments/phase4_consolidation/correct_adv_acc.py
----------------------------------------------------
Recomputes `adv_acc` for sweeps run before attacks/white_box/*.py started
passing true labels to ART.

Why the recorded values are wrong
=================================
Every attack wrapper called `self._attack.generate(x=x)` with no `y`, so ART
fell back to `y = estimator.predict(x)` — its anti-label-leaking default. That
maximises loss away from the model's *prediction*. On an image the model
already gets wrong, that pushes away from the wrong class and often lands on
the true one, and the image is then counted as correctly classified under
attack. Measured on resnet18_at_pgd_eps4: 36.9% of already-misclassified images
were "recovered" this way. The effect is bounded by the clean error rate, so it
is ~1 pp on the 95-98%-accurate baselines and up to 12 pp on the 70-84%
defended checkpoints.

Why it can be corrected without re-running
==========================================
Split the images by whether the model got them right on clean input:

  * originally correct   - predicted label == true label, so ART's fallback
                           target *is* the true label and the attack is
                           identical. `asr` is defined over exactly this
                           subset (utils/metrics.py), so `asr` is unaffected.
  * originally wrong     - a true-label attack can only push further from the
                           true class, so none of them come back. Measured:
                           0.00% survive, against 36.90% under the fallback.

So the corrected adversarial accuracy is just the survivors of the first group:

    adv_acc = clean_acc * (1 - asr)

Verified against a direct true-label run on resnet18_at_pgd_eps4 subset 0:
predicted 45.70%, measured 45.70%.

What this does NOT fix
======================
Perturbation-size columns. C&W and JSMA spent their search on the wrong
objective for originally-misclassified images, so `mean_l2` / `max_l2` /
`mean_linf` / `max_linf` are measured against the wrong reference class for
that subset, and no per-image data survives in raw.csv to restrict the mean
after the fact. Those cells need re-running; this script marks them rather than
pretending otherwise. The bounded attacks' L-inf columns are unaffected because
they are pinned by eps.

Usage
-----
    python experiments/phase4_consolidation/correct_adv_acc.py            # dry run
    python experiments/phase4_consolidation/correct_adv_acc.py --write

    # unmerged shards, which the default pattern does not see
    python experiments/phase4_consolidation/correct_adv_acc.py \
        --pattern 'raw_repeats*.csv' --write

`--write` archives each original beside its replacement as
`raw_uncorrected_labelbug.csv` / `summary_uncorrected_labelbug.csv` and adds an
`adv_acc_source` column recording which values were measured and which derived.

Shards have to be corrected *before* merge_shards.py runs, not after. The merge
refuses to pool tables whose columns disagree, and a corrected raw.csv carries
`adv_acc_source` while a fresh shard does not — so an uncorrected shard blocks
its own merge. Correcting first also keeps the pooled summary honest: the merge
rebuilds it from the combined rows, and rows on two different adv_acc
definitions would average into a number matching neither.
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

from utils.stats import summarise_repeats  # noqa: E402

DISTORTION_COLS = ["mean_l2", "max_l2", "mean_linf", "max_linf"]
UNBOUNDED = {"C&W", "JSMA"}


def correct_cell(raw_path: Path, write: bool) -> dict:
    raw = pd.read_csv(raw_path)
    corrected = raw["clean_acc"] * (1 - raw["asr"])
    shift_pp = (raw["adv_acc"] - corrected) * 100

    # A cell carrying adv_acc_source has already been through this. The
    # arithmetic is idempotent — it is recomputed from clean_acc and asr, which
    # this script never touches — but the archive copy below is not, and a
    # second pass would overwrite the pristine original with the corrected file.
    already_corrected = "adv_acc_source" in raw.columns

    result = {
        "cell": raw_path.parts[-4],
        "attack": raw_path.parts[-3],
        "n_rows": len(raw),
        "mean_shift_pp": shift_pp.mean(),
        "max_shift_pp": shift_pp.max(),
        "distortion_suspect": raw["attack"].iloc[0] in UNBOUNDED,
        "already_corrected": already_corrected,
    }
    if not write or already_corrected:
        return result

    # A shard is raw_repeats10-29.csv sitting beside summary_repeats10-29.csv;
    # a merged cell is raw.csv beside summary.csv. Carry whatever suffix the raw
    # file has across to the summary and to both archive names, so shards pair
    # with their own summary and do not collide with each other or with the
    # cell's merged files.
    suffix = raw_path.stem[len("raw"):]

    # Never clobber an existing archive: it is the only copy of the pre-fix data.
    archive = raw_path.with_name(f"raw{suffix}_uncorrected_labelbug.csv")
    if not archive.exists():
        shutil.copy(raw_path, archive)
    raw["adv_acc"] = corrected
    raw["adv_acc_source"] = "derived: clean_acc*(1-asr), true-label correction"
    raw.to_csv(raw_path, index=False)

    # Rebuild the summary from the corrected rows, keeping every other column's
    # aggregation exactly as the sweep produced it.
    summary_path = raw_path.with_name(f"summary{suffix}.csv")
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        summary_archive = summary_path.with_name(f"summary{suffix}_uncorrected_labelbug.csv")
        if not summary_archive.exists():
            shutil.copy(summary_path, summary_archive)
        for idx, row in summary.iterrows():
            group = raw[raw["eps_over_255"] == row["eps_over_255"]]["adv_acc"]
            stats = summarise_repeats(group.to_numpy())
            summary.at[idx, "adv_acc_mean"] = stats["mean"]
            summary.at[idx, "adv_acc_std"] = stats["std"]
            summary.at[idx, "adv_acc_ci_low"] = stats["ci_low"]
            summary.at[idx, "adv_acc_ci_high"] = stats["ci_high"]
            summary.at[idx, "adv_acc_ci_method"] = stats["ci_method"]
        summary["adv_acc_source"] = "derived: clean_acc*(1-asr), true-label correction"
        summary.to_csv(summary_path, index=False)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="rewrite raw.csv/summary.csv in place")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--pattern", default="raw.csv",
                    help="raw-table filename to correct; use 'raw_repeats*.csv' to reach "
                         "shards that have not been merged into raw.csv yet")
    args = ap.parse_args()

    paths = sorted(Path(p) for p in glob.glob(f"{args.results_dir}/*/*/tables/{args.pattern}"))
    if not paths:
        print(f"no {args.pattern} found under {args.results_dir}")
        return 1

    rows = [correct_cell(p, args.write) for p in paths]
    df = pd.DataFrame(rows)
    df["defended"] = df["cell"].str.contains("_at_")

    pd.set_option("display.width", 200)
    done = int(df["already_corrected"].sum())
    print(f"\n{'DRY RUN — nothing written' if not args.write else 'WRITTEN'}   {len(df)} cells")
    if done:
        print(
            f"  {done} already carry adv_acc_source and were left untouched — the correction "
            f"is idempotent, but re-archiving would overwrite the pre-fix originals.\n"
            f"  Their shift below is reported as ~0, which is the point: it is the check that "
            f"the correction held."
        )
    print("\nadv_acc overstatement removed (pp):")
    print(df.groupby("defended")["mean_shift_pp"].describe()[["count", "mean", "min", "max"]].round(2).to_string())
    print("\nper cell:")
    print(
        df.sort_values("mean_shift_pp", ascending=False)
        [["cell", "attack", "mean_shift_pp", "max_shift_pp", "distortion_suspect"]]
        .round(2).to_string(index=False)
    )

    suspect = df[df["distortion_suspect"]]
    print(
        f"\n{len(suspect)} C&W/JSMA cells also have distortion columns measured against the "
        f"wrong reference class on originally-misclassified images. adv_acc is corrected "
        f"above, but mean_l2/max_l2 are not correctable from raw.csv — re-run those cells "
        f"before quoting perturbation sizes."
    )
    if not args.write:
        print("\nre-run with --write to apply (originals archived as *_uncorrected_labelbug.csv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
