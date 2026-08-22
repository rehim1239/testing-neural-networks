# Analysis reports

Narrative analysis of the completed EuroSAT experiments, written to be mined for Chapter 5.
Every number is taken programmatically from `results/**/tables/summary.csv`, `raw.csv` and the
significance CSVs in `results/tables/` — cross-checked against the generated master tables
(`results/RESULTS_MASTER.md`, `RESULTS_DETAIL.md`). Scope: the nine ε=4/255 cells only; the
Phase-0 CIFAR-10 pilot and the abandoned ε=8/255 training runs are excluded.

| File | Contents |
|---|---|
| `01_attack_phase_report.md` | Undefended baselines: attack-strength ordering, ε-response, C&W/JSMA, architecture comparison, JSMA caveats, cost of testing |
| `02_defence_phase_report.md` | Adversarial training: clean cost, recovery, the widening FGSM–PGD gap, AT-FGSM vs expectation, the C&W anomaly / gradient masking |
| `03_rq_comparison_report.md` | Findings organised by research question (RQ1/RQ2/RQ4), each marked ✅ strong / ⚠️ qualified / ❗ caveat-required, plus the threats-to-validity inventory and a figure-to-section map |
| `04_experimental_design_decisions.md` | Design decisions and their justifications keyed to the Chapter 4 outline (4.1–4.10), with ⚑ flags where the outline mismatches what actually ran |
| `figures/` | PNG + PDF, regenerate with `python experiments/phase4_consolidation/make_analysis_figures.py` |
