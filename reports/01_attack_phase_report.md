# Attack-phase analysis — white-box evasion on undefended EuroSAT checkpoints

**Scope.** The three undefended baselines (ResNet-18, VGG-16-BN, MobileNetV2, fine-tuned on
EuroSAT with the shared recipe) attacked with FGSM, I-FGSM, PGD, C&W and JSMA. L∞ attacks swept
ε ∈ {2, 4, 8, 16}/255; C&W (unbounded L2) and JSMA (L0, γ=0.1) carry no ε budget. Every cell is
n = 30 independent 1,000-image subsets of the 5,400-image held-out test partition, identical
subset seeds across cells (so all comparisons are paired). Data sources:
`results/<model>/<attack>/tables/summary.csv` (means, 95% CIs) and
`results/tables/phase1_significance_effectsizes_<model>_asr.csv` (paired tests, Holm-corrected
within family, Cohen's d_z). Companion figures: `reports/figures/fig1`, `fig6`, `fig7`.

---

## 1. Clean-accuracy baselines

Measured over the same 30 subsets the attacks used (the ASR denominator):

| Model | Clean accuracy % | Params (approx.) |
|---|---|---|
| ResNet-18 | 95.38 | 11.2 M |
| VGG-16-BN | 98.26 | 134 M |
| MobileNetV2 | 96.97 | 2.2 M |

Two things worth stating in Ch.5:

- **The ASR denominator differs by ~3 pp across models.** ASR conditions on originally-correct
  images, so ResNet's ASR is computed over ~954 images per subset and VGG's over ~983. This is
  small but non-zero; it is why robust accuracy (over the whole subset) is reported alongside ASR.
- **Clean accuracy and robustness are uncorrelated here** — VGG has the best clean accuracy and
  the *worst* FGSM robustness (§4). Useful one-liner: high test accuracy tells you nothing about
  adversarial robustness, which is the motivating premise of attack-based testing.

## 2. The headline table — ASR by attack and ε

ASR %, mean over 30 subsets (95% CIs in `RESULTS_DETAIL.md`):

| Attack / ε | ResNet-18 | VGG-16-BN | MobileNetV2 |
|---|---|---|---|
| FGSM 2/255 | 55.91 | 77.27 | 73.35 |
| FGSM 4/255 | 65.44 | 82.38 | 79.91 |
| FGSM 8/255 | 78.19 | 84.68 | 86.00 |
| FGSM 16/255 | 83.53 | 88.17 | 87.99 |
| I-FGSM 2/255 | 94.71 | 97.82 | 94.23 |
| I-FGSM 4/255 | 99.21 | 99.84 | 95.64 |
| I-FGSM 8/255 | 99.92 | 100.00 | 100.00 |
| I-FGSM 16/255 | 99.99 | 100.00 | 100.00 |
| PGD 2/255 | 99.38 | 99.54 | 99.87 |
| PGD 4/255 | 99.99 | 100.00 | 100.00 |
| PGD 8/255 | 100.00 | 100.00 | 100.00 |
| PGD 16/255 | 100.00 | 100.00 | 100.00 |
| C&W (no ε) | 97.99 | 98.98 | 95.67 |
| JSMA (no ε) | 97.30 | 95.42 | 87.82 |

The single most quotable fact: **at the reference budget 8/255, PGD flips every single
originally-correct image on all three architectures** (ASR = 100.00, CI [100.00, 100.00], zero
variance over 30,000 images per model). Undefended EuroSAT classifiers have effectively **zero
white-box robustness** at a perturbation budget generally considered imperceptible.

## 3. The attack-strength ordering (FGSM < I-FGSM < PGD) holds — with quantified gaps

Paired comparisons over the 30 shared subsets (attack family, Holm-corrected):

- **FGSM vs PGD** is enormous at every ε. At 2/255: −43.47 pp on ResNet
  (CI [−44.06, −42.88], p_Holm ≈ 1.5×10⁻⁴², d_z = −27.7), −22.27 pp on VGG, −26.52 pp on
  MobileNet. Even at 16/255 the gap is still 11.8–16.5 pp. **One gradient step is never enough**:
  the cheapest iterative attack already closes most of the distance to 100%.
- **I-FGSM vs PGD** is real but small, and shrinks with ε. On ResNet: −4.67 pp at 2/255
  (d_z = −8.1), −0.78 at 4/255, −0.077 at 8/255 (p_Holm = 2.4×10⁻⁴), −0.014 at 16/255
  (p_Holm = 0.043 — barely clears the corrected threshold). On VGG and MobileNet the two attacks
  are *statistically indistinguishable* from 8/255 upward because both sit at exactly 100%
  (zero-variance cells — the test is reported "not applicable", not "no difference").
  **Interpretation:** random restarts + projection (PGD's additions over I-FGSM) matter only in
  the low-budget regime where the loss surface is worth exploring; once the budget is generous,
  plain iteration saturates the attack.
- **Ceiling effects are pervasive.** 10 of the 36 L∞ baseline cells sit at exactly 100.00% ASR
  with zero variance across subsets. Any Ch.5 statement about "PGD vs X" at ε ≥ 8/255 should be
  phrased as "both at ceiling", not given a p-value.

## 4. ε-response: one-step and iterative attacks have different shapes

See `fig1_baseline_asr_vs_eps`. FGSM's ASR grows *sub-linearly* and never reaches the ceiling —
the marginal pp of ASR per doubling of ε on ResNet is +9.5 (2→4), +12.8 (4→8), +5.3 (8→16); on
VGG only +5.1, +2.3, +3.5. FGSM stalls in the 84–88% range at 16/255 on all three models: a
single gradient step overshoots at large ε (the well-known FGSM curvature artefact). The
iterative attacks, by contrast, are already ≥94% at the *smallest* budget and hit the ceiling by
4–8/255. **The ε sweep therefore discriminates between attacks mainly at 2–4/255**; at the
reference 8/255 it discriminates between FGSM and everything else only.

## 5. The budget-free attacks: C&W and JSMA

- **C&W reaches 95.7–99.0% ASR with no budget at all**, as a minimum-norm attack should — but
  note it does *not* reach 100% and sits 1.0–4.3 pp *below* PGD-16/255 on every baseline
  (ResNet −2.01, VGG −1.02, MobileNet −4.33). An unbounded attack underperforming a bounded one
  is an attack-implementation artefact, not model robustness; on the baselines the deficit is
  small enough to note in one sentence. It becomes a central finding on the defended models
  (see `02_defence_phase_report.md` §6).
- **C&W's minimum-perturbation radii** (`mean_l2`: ResNet 0.144 [0.143, 0.145]; VGG 0.149
  [0.148, 0.150]; MobileNet 0.116 [0.115, 0.117]; mean L∞ equivalent: 2.46, 3.37 and 2.63/255
  respectively) measure the natural decision margin of each model and justify the 4/255
  adversarial-training budget. ❗ **Quote these only with the recorded caveat**: for the
  originally-misclassified images (2–5% of each subset) the perturbation was optimised against
  the wrong reference class, so the repo's own policy (`RESULTS_MASTER.md`) is to treat stored
  C&W/JSMA perturbation sizes as indicative pending a re-run. The contamination is bounded by
  the misclassification rate, but say so if you cite the numbers.
- **JSMA is the weakest of the strong attacks and the noisiest measurement in the study.** Its
  ASR (97.3 / 95.4 / 87.8%) trails C&W on every model, and its 95% CIs are 3–15× wider than any
  other attack's (MobileNet JSMA: [85.57, 90.07] — a 4.5 pp interval against C&W's 0.44 pp).

### The JSMA caveat block (ready for Ch.4)

Three sentences that must appear wherever JSMA numbers do:

1. ART's `SaliencyMapMethod` has no untargeted mode; called without labels it assigns each image
   a **uniformly random incorrect target class** and success is then scored as "prediction ≠ true
   label". The reported JSMA is therefore a random-target targeted attack under an untargeted
   criterion.
2. This makes it **strictly weaker than a true untargeted JSMA** — the attack pushes toward one
   arbitrary class rather than the nearest one — which is the likely reason it trails PGD and
   C&W, and the reason it should not be read as "the saliency-map family is weak".
3. The per-image random target adds a **variance source no other attack has**: baseline
   per-subset ASR sd is 1.93 pp (ResNet), 4.04 pp (VGG), 6.03 pp (MobileNet) against C&W's
   0.49 / 0.30 / 0.59 pp on the same subsets — a 4–13× inflation (`fig6`). Quote JSMA intervals,
   not point estimates.

## 6. Architecture comparison on the undefended checkpoints

- **Under FGSM the ordering is clear and stable across all four ε: ResNet-18 most robust,
  VGG-16-BN least, MobileNetV2 between them.** At 2/255 the ResNet–VGG gap is 21.4 pp of ASR
  (55.91 vs 77.27). Notable because VGG has 12× ResNet's parameters and the *best* clean
  accuracy.
- **Under the iterative and optimisation attacks the ordering compresses to near-nothing** —
  every model is within ~1 pp of every other by PGD, and all reach 100% at 8/255. **The
  architecture question is only answerable with weak attacks on undefended models**; strong
  attacks saturate and erase the differences. (The ordering question becomes interesting again
  after adversarial training — see the defence report.)
- The only strong-attack signal: **MobileNetV2 resists C&W and JSMA slightly but measurably
  more** (C&W 95.67 vs 97.99/98.98; JSMA 87.82 vs 97.30/95.42) — yet has the *smallest* C&W
  decision margin (mean_l2 0.116). A candidate explanation is its depthwise-separable gradients
  being less informative per step, worth a cautious sentence rather than a claim.

## 7. The cost of testing (throughput)

Mean attack throughput on the baseline cells (A100, batch 128; `fig7`):

| img/s | FGSM | I-FGSM | PGD | JSMA | C&W |
|---|---|---|---|---|---|
| ResNet-18 | 4,658 | 991 | 292 | 4.9 | 0.75 |
| VGG-16-BN | 1,966 | 284 | 74.6 | 1.6 | 0.30 |
| MobileNetV2 | 2,864 | 529 | 144 | 2.4 | 0.50 |

**The strongest test costs ~6,000× the weakest** (FGSM → C&W spans 3.8 orders of magnitude on
every architecture), and the cost ordering is exactly the strength ordering. For the
testing-methodology framing: PGD at 16–26× FGSM's cost buys the jump from ~78% to 100% ASR,
while C&W at a further ~250–390× buys a *measurement* (the minimum-norm margin) rather than more
success. That is the practical argument for PGD as the default test and C&W as the metrology
instrument.

## 8. Statistical protocol notes for Ch.5

- All attack-vs-attack and ε-vs-ε comparisons are **paired over 30 shared subsets**; effect
  sizes are enormous (|d_z| 8–28 for every FGSM-vs-iterative contrast), so significance is never
  in doubt where the test applies — the CIs are the informative quantity.
- The zero-variance ceiling cells (ASR exactly 1.0000) make paired tests undefined; the
  significance CSVs mark them `test_applicable = False`. Report those as "at ceiling; test not
  applicable".
- One near-miss worth honesty: on ResNet, **C&W vs JSMA ASR differs by only +0.69 pp
  (CI [−0.02, +1.41], p_Holm = 0.058)** — on the undefended ResNet the two attacks are not
  distinguishable at the corrected threshold. On VGG and MobileNet they are (Holm-significant,
  C&W stronger by 3.6 and 7.8 pp).
