"""
experiments/phase4_consolidation/recover_checkpoints.py
--------------------------------------------------------
Rebuilds a cell's `raw.csv` from the per-subset crash-recovery files in
`tables/_checkpoints/` after a job died before writing its tables.

Why not just concatenate them
=============================
`_checkpoints/` is append-only and never cleared, so it accumulates files from
every run that ever touched the cell. In this repository that is not
hypothetical: on 2026-08-13 a 10-repeat re-run overwrote subsets 00-09 of the
three baseline C&W and JSMA cells and left subsets 10-29 behind from an
August 4 run that predated the true-label fix. A bare
`pd.concat(glob("*.csv"))` there returns a plausible-looking 30-row table in
which two thirds of the rows were produced by a different attack, carry a
different schema, and report an `adv_acc` inflated by up to 3.8 pp — with no
error raised.

So this refuses to merge files that disagree on anything that defines the
experiment, and reports what it found rather than guessing:

  * differing columns          -> different code versions
  * differing attack/n_samples -> different experiments
  * differing mtime clusters   -> warns, since that is the signature above
  * duplicate subset indices   -> would double-weight those subsets

Usage
-----
    # what is recoverable, and is it self-consistent?
    python experiments/phase4_consolidation/recover_checkpoints.py \
        --cell resnet18 --attack cw

    # write raw.csv from it
    python experiments/phase4_consolidation/recover_checkpoints.py \
        --cell resnet18 --attack cw --write

    # drop files older than the newest run before recovering
    python experiments/phase4_consolidation/recover_checkpoints.py \
        --cell resnet18 --attack cw --newest-run-only --write

    # remove stale files outright (they are also in tables/runs/ archives)
    python experiments/phase4_consolidation/recover_checkpoints.py --purge-stale
"""

from __future__ import annotations

import argparse
import glob
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.stats import summarise_metrics_by_group  # noqa: E402

METRIC_COLS = [
    "clean_acc", "adv_acc", "asr",
    "mean_linf", "max_linf", "mean_l2", "max_l2",
    "mean_linf_success", "max_linf_success", "mean_l2_success", "max_l2_success",
    "n_success", "elapsed_sec", "throughput_img_s",
]

# Runs are separated by SCHEMA, not by mtime. mtime is not trustworthy here:
# a `git checkout`/`pull` rewrites it for every file the pull touched, so files
# from one run can end up spread across days. Observed directly —
# mobilenet_v2/fgsm's 120 checkpoint files span 08-08 to 08-13 while sharing a
# single schema, i.e. one run; clustering those by mtime would condemn 74
# perfectly good files. The column set, by contrast, changes only when the code
# that wrote it changed, which is exactly the boundary that matters.
#
# The trade-off is that two runs of the *same* code version are indistinguishable
# here. That is the safe direction to fail: such files are interchangeable, and
# the duplicate-subset check below catches any genuine overlap.


def _load(paths: list[Path]) -> tuple[pd.DataFrame, list[str]]:
    frames = [pd.read_csv(p) for p in paths]
    cols = [set(f.columns) for f in frames]
    problems = []
    if any(c != cols[0] for c in cols[1:]):
        diff = sorted(set().union(*cols) - set.intersection(*cols))
        problems.append(
            f"files disagree on columns (e.g. {diff[:4]}) — produced by different code versions"
        )
    combined = pd.concat(frames, ignore_index=True)
    for col in ("attack", "n_samples"):
        if col in combined.columns and combined[col].nunique() > 1:
            problems.append(
                f"files disagree on '{col}' ({sorted(combined[col].unique())[:4]}) — different experiments"
            )
    if "subset_idx" in combined.columns:
        dupes = sorted(combined[combined.duplicated(["eps_over_255", "subset_idx"], keep=False)]
                       ["subset_idx"].unique()) if "eps_over_255" in combined.columns else []
        if dupes:
            problems.append(f"subset_idx {dupes} appears more than once — pooling double-weights it")
    return combined, problems


def _run_groups(paths: list[Path]) -> list[list[Path]]:
    """
    Group files by schema, newest group last. `newest` is decided by the most
    recent mtime within each group — mtime is unreliable for *separating* runs
    but fine for ordering groups that schema has already separated.
    """
    by_schema: dict[tuple, list[Path]] = {}
    for p in paths:
        by_schema.setdefault(tuple(pd.read_csv(p, nrows=0).columns), []).append(p)
    return sorted(
        by_schema.values(),
        key=lambda g: max(p.stat().st_mtime for p in g),
    )


def _subset_range(paths: list[Path]) -> str:
    idx = sorted({int(p.stem.split("subset")[1]) for p in paths if "subset" in p.stem})
    if not idx:
        return "?"
    return f"{idx[0]}-{idx[-1]}" if idx == list(range(idx[0], idx[-1] + 1)) else f"{idx}"


def inspect(tables_dir: Path, newest_only: bool, write: bool) -> dict:
    ckpt_dir = tables_dir / "_checkpoints"
    paths = sorted(ckpt_dir.glob("*.csv"))
    cell = f"{tables_dir.parts[-4]}/{tables_dir.parts[-3]}"
    if not paths:
        return {"cell": cell, "n_files": 0, "runs": [], "problems": ["no checkpoint files"], "wrote": False}

    groups = _run_groups(paths)
    runs = [
        {"n": len(g),
         "when": datetime.fromtimestamp(max(p.stat().st_mtime for p in g)).strftime("%Y-%m-%d %H:%M"),
         "subsets": _subset_range(g),
         "paths": g}
        for g in groups
    ]
    use = groups[-1] if (newest_only and len(groups) > 1) else paths
    combined, problems = _load(use)
    if len(groups) > 1 and not newest_only:
        problems.insert(0, f"{len(groups)} distinct code versions present — pass "
                           f"--newest-run-only to use just the most recent")

    result = {"cell": cell, "n_files": len(paths), "n_used": len(use),
              "runs": runs, "problems": problems, "wrote": False}
    if not write or problems:
        return result

    raw_path = tables_dir / "raw.csv"
    if raw_path.exists():
        archive = raw_path.with_name("raw_prerecovery.csv")
        if not archive.exists():
            shutil.copy(raw_path, archive)
    combined = combined.sort_values(
        [c for c in ("eps_over_255", "subset_idx") if c in combined.columns]
    ).reset_index(drop=True)
    combined.to_csv(raw_path, index=False)

    metrics = [c for c in METRIC_COLS if c in combined.columns]
    summary = summarise_metrics_by_group(
        combined, group_cols=["attack", "eps", "eps_over_255"], metric_cols=metrics,
    )
    summary.to_csv(tables_dir / "summary.csv", index=False)
    result["wrote"] = True
    return result


def purge_stale(results_dir: str, write: bool) -> int:
    """Delete checkpoint files belonging to any run older than the newest."""
    removed = 0
    for d in sorted(glob.glob(f"{results_dir}/*/*/tables/_checkpoints")):
        paths = sorted(Path(d).glob("*.csv"))
        if not paths:
            continue
        groups = _run_groups(paths)
        if len(groups) < 2:
            continue
        stale = [p for g in groups[:-1] for p in g]
        cell = f"{Path(d).parts[-4]}/{Path(d).parts[-3]}"
        print(f"  {cell:34s} {len(stale):3d} stale (subsets {_subset_range(stale)}) vs "
              f"{len(groups[-1]):3d} current (subsets {_subset_range(groups[-1])})")
        if write:
            for p in stale:
                p.unlink()
        removed += len(stale)
    return removed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--cell", default="*")
    ap.add_argument("--attack", default="*")
    ap.add_argument("--newest-run-only", action="store_true",
                    help="use only the most recent run's checkpoint files")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--purge-stale", action="store_true",
                    help="delete checkpoint files from superseded runs across every cell "
                         "(they are also preserved in tables/runs/ archives)")
    args = ap.parse_args()

    if args.purge_stale:
        print(f"\n{'DRY RUN — nothing deleted' if not args.write else 'DELETED'}\n")
        n = purge_stale(args.results_dir, args.write)
        print(f"\n{n} stale checkpoint file(s)" +
              ("" if args.write else "\nre-run with --write to delete"))
        return 0

    pattern = f"{args.results_dir}/{args.cell}/{args.attack}/tables"
    dirs = [d for d in sorted(glob.glob(pattern)) if (Path(d) / "_checkpoints").exists()]
    if not dirs:
        print(f"no _checkpoints directories under {pattern}")
        return 1

    rc = 0
    for d in dirs:
        r = inspect(Path(d), args.newest_run_only, args.write)
        print(f"\n{r['cell']}  —  {r['n_files']} checkpoint file(s)")
        for run in r["runs"]:
            print(f"    schema group (newest file {run['when']}): {run['n']} files, "
                  f"subsets {run['subsets']}")
        if r["problems"]:
            rc = 1
            for p in r["problems"]:
                print(f"    REFUSED: {p}")
        else:
            print(f"    {r['n_used']} file(s) consistent — "
                  f"{'written to raw.csv + summary.csv' if r['wrote'] else 'pass --write to rebuild'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
