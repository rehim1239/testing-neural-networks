# Comparison analysis by research question — candidate findings for Chapter 5

Each finding below is self-contained: claim, evidence, statistical support, caveats, and where
it belongs. Marked **✅ strong** (safe to state plainly), **⚠️ qualified** (state with its
qualifier), or **❗ caveat-required** (only citable alongside its caveat). Sources: the per-cell
`summary.csv`/`raw.csv` tables, the Holm-corrected significance CSVs in `results/tables/`, and
the two phase reports in this directory. Figures: `reports/figures/fig1`–`fig7`.

RQ3 (CIFAR-10 → EuroSAT transfer) is not covered: the CIFAR-10 control grid was not run, so the
honest treatment is one sentence in Ch.6 moving it to future work.

---

## RQ1 — How does robustness degrade with ε across attacks of increasing strength?

**F1.1 ✅ The theoretical strength ordering FGSM < I-FGSM < PGD holds empirically in all 36
baseline L∞ cells, without exception.**
Every paired contrast in the attack family is either Holm-significant in the predicted direction
(|d_z| up to 27.8) or a tie at the 100% ceiling. No inversion occurs at any (model, ε).
*Placement: opening result of Ch.5 §RQ1; `fig1`.*

**F1.2 ✅ Undefended EuroSAT classifiers have zero measurable robustness at the reference
budget.** PGD-40 at 8/255: ASR = 100.00%, CI [100.00, 100.00], on all three architectures
(90,000 attacked images total). At 4/255 ResNet survives 0.01% and the others 0%.
*The headline number of the dissertation. Placement: Ch.5 §RQ1 and the abstract.*

**F1.3 ✅ The gap between one-step and iterative attacks is the dominant effect in the study —
larger than any architecture or ε effect.** FGSM trails PGD by 43.5 pp (ResNet, 2/255) down to
11.8 pp (VGG, 16/255); d_z never below 11 where testable. Iteration, not budget, is what makes
an attack strong: I-FGSM at 2/255 beats FGSM at 16/255 in every model.
*Placement: Ch.5 §RQ1 core; motivates the testing claim in F4.3.*

**F1.4 ✅ PGD's refinements over I-FGSM matter only below ~4/255.** I-FGSM vs PGD: −4.7 pp at
2/255 on ResNet (d_z = −8.1) shrinking to −0.08 pp at 8/255; identical (both 100%) on VGG and
MobileNet from 8/255 up. *Placement: Ch.5 §RQ1, one paragraph; ties to attack-mechanics in Ch.3.*

**F1.5 ⚠️ FGSM saturates at 84–88% ASR and never reaches the ceiling** — its marginal gain per
ε-doubling falls to +2–5 pp by 16/255 (single-step overshoot at large budgets). Qualifier: this
is a property of the one-step linearisation, not a robustness floor — the same images fall to
I-FGSM at 2/255. *Placement: Ch.5 §RQ1; links to Ch.3's curvature discussion.*

**F1.6 ✅ Ten of 36 baseline L∞ cells sit at exactly 100% ASR with zero variance**, making
paired tests undefined there. Report such cells as "at ceiling, test not applicable" — this is
a designed-in honesty point for the statistical protocol section.
*Placement: Ch.4 statistical protocol + wherever ceiling cells appear.*

**F1.7 ⚠️ C&W achieves 95.7–99.0% ASR with no budget, but sits 1.0–4.3 pp below PGD-16/255 on
every baseline** — an unbounded attack should dominate a bounded one, so even on undefended
models C&W's optimiser leaves a small residue of unflipped images. Qualifier: small enough to
note; becomes decisive under defence (F4.6). *Placement: Ch.5 §RQ1 transition into the C&W
discussion.*

**F1.8 ❗ C&W's minimum-perturbation radii put EuroSAT's natural decision margin at ~2.5–3.4/255**
(mean L2 0.116–0.149; ResNet 0.144, VGG 0.149, MobileNet 0.116), which justifies both the ε grid
and the 4/255 training budget. Caveat (must accompany any citation): for originally-misclassified
images (2–5% per subset) the stored perturbation was computed against the wrong reference class;
the repo treats stored C&W/JSMA perturbation sizes as indicative pending a re-run.
*Placement: Ch.4 (budget justification), flagged as approximate.*

**F1.9 ❗ JSMA's numbers carry a disclosure obligation.** ART's JSMA is internally targeted at a
uniformly random wrong class (no untargeted mode exists), scored under an untargeted criterion.
Consequences: (a) it is strictly weaker than true untargeted JSMA — do not read it as "the
saliency family is weak"; (b) it carries 4–13× the between-subset variance of C&W (sd 1.9–6.0 pp
baseline, 6.9–11.4 pp defended); quote intervals, never points.
*Placement: Ch.4 protocol (the three-sentence caveat block in report 01 §5) + Ch.5 wherever JSMA
appears.*

## RQ2 — How does robustness vary across architectures?

**F2.1 ✅ Under FGSM the architecture ordering is clean and stable at every ε: ResNet-18 most
robust, MobileNetV2 middle, VGG-16-BN least.** ResNet–VGG gap: 21.4 pp of ASR at 2/255 (55.91
vs 77.27), still 4.6 pp at 16/255. *Placement: Ch.5 §RQ2 opening; `fig1`.*

**F2.2 ✅ Clean accuracy does not predict robustness.** VGG-16-BN: best clean accuracy (98.26%),
12× ResNet's parameters, worst FGSM robustness. *Placement: Ch.5 §RQ2 and the introduction's
motivation ("testing beyond test accuracy").*

**F2.3 ✅ Strong attacks erase the architecture differences on undefended models.** Under PGD
all three models are within 0.6 pp by 2/255 and identical (100%) from 8/255. **The architecture
question is only measurable with weak attacks or defended models** — an important methodological
observation: the discriminating power of a test depends on where the systems sit relative to the
test's ceiling. *Placement: Ch.5 §RQ2 core.*

**F2.4 ⚠️ MobileNetV2 resists the budget-free attacks slightly more than the larger models**
(C&W 95.67% vs 97.99/98.98; JSMA 87.82% vs 97.30/95.42, all Holm-significant) despite the
smallest C&W margin (mean L2 0.116). Qualifier: mechanism unproven — a cautious sentence about
depthwise-separable gradient quality at most. *Placement: Ch.5 §RQ2, minor paragraph.*

**F2.5 ⚠️ Adversarial training reverses the architecture ordering.** After AT-PGD, VGG-16-BN —
the *least* robust baseline — becomes the most robust model on both axes (robust acc 28.44% vs
19.76/20.70 at PGD-8/255; clean 84.09% vs 70.54/75.83) and converts clean accuracy into
robustness ~2× more efficiently (2.0 robust pp per clean pp vs 0.80/0.98). Matches the
capacity-helps-AT literature. Qualifier: single training run per checkpoint — training-run
variance unbounded. *Placement: Ch.5 §RQ2×RQ4 bridge; `fig3`. One of the best findings in the
study.*

**F2.6 ⚠️ But the reversal is attack-dependent: defended VGG is the weakest model under the
budget-free attacks** (C&W ASR 80.39% and JSMA 83.72% on AT-PGD — the highest defended values in
the grid, and its C&W-anomaly gap is the smallest). No single "most robust architecture" claim
survives all five attacks; robustness rankings are attack-relative. Qualifier: defended C&W/JSMA
numbers partly measure attack failure (F4.6), so read this as "the ranking is unstable", not as
precise magnitudes. *Placement: Ch.5 §RQ2 closing; guards against over-claiming F2.5.*

## RQ4 — How much robustness does adversarial training recover, at what cost, and does the
## attack ordering survive?

**F4.1 ✅ Adversarial training works on EuroSAT: robust accuracy at PGD-8/255 rises from 0.00%
to 19.8–28.4% (AT-PGD), and ASR under the L∞ attacks at 8/255 falls by 27–46 pp (11.7–53.3 pp
once the budget-free attacks are included).** All defended-vs-baseline
contrasts Holm-significant, paired over shared subsets. *Placement: Ch.5 §RQ4 opening; `fig4`.*

**F4.2 ✅ The price is steep: 14–25 pp of clean accuracy** — well above the registered 2–6 pp
expectation, because 4/255 is already ~1.2–1.6× EuroSAT's natural margin (F1.8). The
robustness–accuracy trade-off on this domain is a cliff, not a tax. *Placement: Ch.5 §RQ4;
`fig3` carries this figure-of-merit alone.*

**F4.3 ✅ The attack hierarchy survives the defence, and the FGSM→PGD gap widens in every cell:
baselines 14.0–21.8 pp, defended 24.3–46.5 pp — non-overlapping ranges.** The registered central
prediction, confirmed: the stronger the model, the more the choice of test attack matters; weak
tests lose informativeness exactly where the stakes are highest.
*Placement: the RQ4 headline and the dissertation's thesis-level claim; `fig2`.*

**F4.4 ✅ The AT-FGSM diagnostic delivered on ResNet-18: a weak test certifies what a strong
test rejects.** Under FGSM-8/255, AT-FGSM and AT-PGD are statistically indistinguishable
(44.18 vs 44.26 ASR, p_Holm = 1.0); under PGD-8/255 AT-FGSM collapses to 7.37% robust accuracy
vs AT-PGD's 19.76% (ASR 90.64 vs 72.00). An evaluation that stops at FGSM cannot tell a sound
defence from a broken one. *Placement: Ch.5 §RQ4 — arguably the study's single sharpest
testing-methodology result.*

**F4.5 ⚠️ Catastrophic overfitting was architecture-dependent, not universal: VGG and MobileNet
AT-FGSM did not collapse** (PGD-8/255 robust acc 23.76% and 22.29%, within ~5 pp of their
AT-PGD). Best-robust checkpoint selection (VGG AT-FGSM peaked at epoch 8/30) is the likely
mitigator. Qualifier: single seed per checkpoint; the collapse/no-collapse boundary cannot be
generalised from one run each. *Placement: Ch.5 §RQ4, immediately after F4.4 — the honest
counterpoint that strengthens rather than weakens the chapter.*

**F4.6 ✅ The C&W anomaly: under adversarial training, unbounded C&W underperforms bounded
PGD-16/255 by 14.8–50.9 pp (baselines: 1.0–4.3 pp; ranges disjoint).** Convergence re-runs at
max_iter = 200 moved ASR ≤ 0.3 pp, ruling out under-optimisation. Interpretation: the defence
breaks the *attack's optimiser*, not the attacker's options — a gradient-masking-adjacent
failure mode detected only because the suite contained two differently-constructed strong
attacks. Defended C&W/JSMA ASR must be read as attack-brittleness evidence, never as a
robustness measurement. *Placement: Ch.5 §RQ4 discussion + threats-to-validity; `fig5`. This
finding is the study's own AutoAttack argument, derived from its own data.*

**F4.7 ⚠️ One contrast remains unresolved: MobileNet JSMA, AT-FGSM vs AT-PGD** (−5.19 pp,
CI [−11.12, +0.73], p_Holm = 0.084, d_z = −0.33; n = 30 gives 41% power, n ≈ 76 needed).
State it as "a small difference the data cannot resolve". *Placement: wherever MobileNet
defended JSMA is tabulated.*

**F4.8 ✅ Testing cost scales with test strength — FGSM to C&W spans ~3.8 orders of magnitude
(4,658 → 0.75 img/s on ResNet), and cost order = strength order.** PGD at 16–26× FGSM's cost
buys the 78%→100% jump; C&W at a further ~250–390× buys a measurement, not more success. Practical
recommendation a examiner can quote: PGD as the routine test, C&W as periodic metrology, FGSM
only ever as a smoke test. *Placement: Ch.5 discussion, testing-methodology angle; `fig7`.*

---

## Threats to validity — inventory for Ch.5

All of these are already documented in the repo; none is fatal, all must be stated.

1. **JSMA target policy** (F1.9): internally targeted at a random class; weaker than true
   untargeted JSMA and noisier than every other attack.
2. **Defended C&W/JSMA measure the attack, not the model** (F4.6): quote as diagnostic only.
3. **Stored C&W/JSMA perturbation sizes** carry the wrong-reference-class contamination on
   originally-misclassified images (~2–5%); treated as indicative pending re-run (F1.8).
4. **Nine JSMA cells have derived adv_acc** (`clean_acc × (1 − ASR)`, recorded in
   `adv_acc_source`); ASR itself is unaffected. Prefer ASR when quoting JSMA.
5. **Single training seed per defended checkpoint** — the planned 3-seed ResNet-18 repetition
   was not run, so training-run variance is unbounded; defended-vs-defended differences of a few
   pp (F2.5, F4.5, F4.7) inherit this caveat.
6. **GPU provenance**: the ResNet sweeps predate explicit A100 pinning, so runtime comparisons
   (F4.8) assume, but cannot prove, identical hardware across models; accuracy results are
   unaffected. Within C&W jobs, cuda:0 ran 12–15% slower than cuda:1 — consistent across models,
   so unbiased for comparisons.
7. **Effective attack config differs from `config.yaml`**: the sweeps ran C&W at
   max_iter = 60, binary-search steps 9, batch 128 (SLURM overrides). Ch.4 must report the
   effective values, not the config file's.
8. **Scope bounds**: L∞-bounded untargeted evasion only; single dataset (EuroSAT); ε grid of
   four points; no CIFAR-10 control (RQ3 → future work); black-box and backdoor quadrants out of
   scope by design.

## Suggested figure-to-section mapping

| Figure | Belongs in |
|---|---|
| `fig1_baseline_asr_vs_eps` | Ch.5 §RQ1 (F1.1–F1.5) |
| `fig2_defended_asr_vs_eps` | Ch.5 §RQ4 (F4.3) |
| `fig3_tradeoff_clean_vs_robust` | Ch.5 §RQ4 headline (F4.2, F2.5) |
| `fig4_recovery_by_attack` | Ch.5 §RQ4 (F4.1) |
| `fig5_cw_anomaly_gap` | Ch.5 §RQ4 discussion (F4.6) |
| `fig6_jsma_subset_variance` | Ch.4 protocol or Ch.5 limitations (F1.9) |
| `fig7_throughput` | Ch.5 discussion (F4.8) |
