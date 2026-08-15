# Legacy shard — do not merge

`raw_repeats05-29.csv` / `summary_repeats05-29.csv` are from an early JSMA run
(2026-08-04) that predates two fixes. They are kept as evidence that the bugs
existed and were caught, **not** as usable data. They live in this subdirectory
so that `merge_shards.py`'s non-recursive `glob("raw_repeats*.csv")` cannot
sweep them into `raw.csv`.

Two reasons they are unusable:

1. **`subset_idx` does not match `subset_seed`.** The file records
   `subset_idx` 0-24, but its seeds are the seeds `derive_subset_seeds(42, 30)`
   assigns to true indices **5-29** — the repeat offset was applied when drawing
   the subsets but never when labelling the rows. Merging it would have
   double-counted subsets 5-9 under the wrong indices. This is the bug that
   `--repeat_offset` and the `raw_repeatsNN-MM.csv` naming were introduced to
   prevent, which is why the shard is named `05-29` while its rows say `0-24`.

2. **16-column schema.** No `variant`, no `mean/max_{l2,linf}_success`, no
   `executor_device`. `merge_shards.py` refuses on this divergence, which is how
   the problem was found.

It also predates the `adv_acc` label-bug correction (see
`../raw_uncorrected_labelbug.csv` for the same issue in the main table).

Superseded by job 11301465 (`../raw_repeats10-29.csv`), which covers subsets
10-29 with correct indices and the current schema.
