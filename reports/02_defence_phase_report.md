# Defence-phase analysis — adversarial training on EuroSAT

**Scope.** Six defended checkpoints — {ResNet-18, VGG-16-BN, MobileNetV2} × {AT-PGD, AT-FGSM} —
trained at ε = 4/255 (AT-PGD: PGD-7, step 1/255, random start; AT-FGSM: single-step FGSM), 30
epochs, best-robust-checkpoint selection on a held-out robust-validation split carved from the
training partition. Each was re-evaluated with the full five-attack sweep on the same 30 subset
seeds as the baselines, so **every defended-vs-baseline comparison is paired**. Data:
`results/<model>_at_{pgd,fgsm}_eps4/<attack>/tables/summary.csv`, defence-family statistics in
`results/tables/phase1_significance_effectsizes_<model>_defence_asr.csv`. Figures: `fig2`–`fig6`.

The evaluation grid is unchanged (ε ∈ {2,4,8,16}/255, reference 8/255), so robustness is
reported both inside and outside the training budget — the training 4/255 and the evaluation ε
are different quantities.

---

## 1. Training outcomes and the clean-accuracy cost

| Model | Variant | Clean % | Δ vs baseline | Robust % (PGD 8/255) | Selected epoch |
|---|---|---|---|---|---|
| ResNet-18 | Baseline | 95.38 | — | 0.00 | — |
| ResNet-18 | AT-PGD | 70.54 | −24.84 pp | 19.76 | 21/30 |
| ResNet-18 | AT-FGSM | 78.75 | −16.63 pp | 7.37 | 17/30 |
| VGG-16-BN | Baseline | 98.26 | — | 0.00 | — |
| VGG-16-BN | AT-PGD | 84.09 | −14.16 pp | 28.44 | 29/30 |
| VGG-16-BN | AT-FGSM | 82.91 | −15.35 pp | 23.76 | 8/30 |
| MobileNetV2 | Baseline | 96.97 | — | 0.00 | — |
| MobileNetV2 | AT-PGD | 75.83 | −21.14 pp | 20.70 | 28/30 |
| MobileNetV2 | AT-FGSM | 75.99 | −20.98 pp | 22.29 | 19/30 |

- **The clean cost is heavy — 14 to 25 pp** — far above the 2–6 pp registered expectation. On
  EuroSAT at 4/255 (already 1.2–1.6× the models' natural C&W margin) adversarial training buys
  robustness by giving up a large slice of clean competence. This departure from expectation is
  a finding, not a failure: EuroSAT's decision margins are much tighter than CIFAR-10 folklore
  assumes.
- **Robust-checkpoint selection earned its place**: VGG AT-FGSM peaked at epoch 8 of 30 —
  last-epoch selection would have shipped a robust-overfitted checkpoint. Cite Rice et al.
  (2020) here.
- **Trade-off efficiency differs sharply by architecture** (`fig3`): robust pp gained per clean
  pp paid at PGD-8/255 — VGG 2.0, MobileNet 0.98, ResNet 0.80. **VGG-16-BN converts capacity
  into robustness roughly twice as efficiently as the smaller models**, consistent with the
  capacity-helps-AT literature (and it has 12–60× the parameters).

## 2. How much robustness was recovered

ASR reduction (baseline − defended, pp) at the reference budget (8/255 for L∞; C&W/JSMA have no
budget). All contrasts Holm-significant with |d_z| mostly > 3 unless noted:

| Cell | FGSM | I-FGSM | PGD | C&W | JSMA |
|---|---|---|---|---|---|
| ResNet-18 AT-PGD | −33.9 | −40.3 | −28.0 | −44.6 | −36.0 |
| ResNet-18 AT-FGSM | −34.0 | −27.1 | **−9.4** | −28.7 | −34.8 |
| VGG-16-BN AT-PGD | −46.0 | −46.4 | −33.8 | −18.6 | −11.7 |
| VGG-16-BN AT-FGSM | −40.5 | −40.5 | −28.7 | −24.8 | −16.6 |
| MobileNetV2 AT-PGD | −37.6 | −39.8 | −27.3 | −48.8 | −19.1 |
| MobileNetV2 AT-FGSM | −39.7 | −40.5 | −29.3 | −53.3 | −24.2 |

In robust-accuracy terms the picture at PGD-8/255: from **0.00% on every baseline** to 19.8–28.4%
(AT-PGD). Substantial, real, and Holm-significant — but no defended model gets close to clean
performance; at 16/255 every defended model still loses ≥ 93% of originally-correct images to
PGD.

**Robustness never extends far beyond the training budget:** under PGD at ε = 2/255 (inside the
4/255 training budget) defended ASR is 10.3–14.8% in five of the six cells (ResNet AT-FGSM is
the outlier at 32.1%); at 16/255 (4× budget) PGD ASR is back to 93.3–98.0% everywhere.
Adversarial training moved the wall, it did not remove it (`fig2`).

## 3. The attack hierarchy survives the defence — and the FGSM–PGD gap *widens*

The FGSM < I-FGSM < PGD ordering holds in every defended cell (`fig2`). More important for the
testing framing, the FGSM-to-PGD ASR gap at 8/255 grows in every single cell:

| Model | Baseline | AT-PGD | AT-FGSM |
|---|---|---|---|
| ResNet-18 | 21.8 pp | 27.7 pp | **46.5 pp** |
| VGG-16-BN | 15.3 pp | 27.5 pp | 27.1 pp |
| MobileNetV2 | 14.0 pp | 24.3 pp | 24.4 pp |

Baselines span 14.0–21.8 pp; defended cells 24.3–46.5 pp — **the ranges do not overlap**. This
is the registered central RQ4 prediction, confirmed: *the more robust the model, the more the
choice of test attack matters*. A test suite that stops at FGSM overstates the robustness of a
hardened model by 24–46 pp of ASR; a weak test degrades exactly when its verdict matters most.

## 4. AT-FGSM and catastrophic overfitting: the expected collapse happened only on ResNet-18

Registered expectation: AT-FGSM shows high FGSM robustness but *near-zero* PGD robustness. What
the data shows is more architecture-dependent and more interesting:

- **ResNet-18 AT-FGSM is the textbook case.** Under FGSM-8/255 it is statistically
  *indistinguishable from AT-PGD* (ASR 44.18 vs 44.26, paired p_Holm = 1.0, d_z = −0.05) — a
  weak test certifies the two defences as equivalent. Under PGD-8/255 it collapses: ASR 90.64 vs
  AT-PGD's 72.00, robust accuracy 7.37% vs 19.76%. **The cheap defence passes the cheap test and
  fails the expensive one** — the single cleanest demonstration in the study that FGSM-only
  evaluation is actively misleading.
- **VGG and MobileNet AT-FGSM did not collapse.** VGG AT-FGSM holds 23.76% PGD-8/255 robust
  accuracy (vs AT-PGD's 28.44); MobileNet AT-FGSM at 22.29% actually *edges out* its AT-PGD
  (20.70%). Full catastrophic overfitting is known to be capacity- and schedule-dependent;
  with early best-robust checkpointing (VGG selected epoch 8) the collapse can be dodged.
  Report the expectation, the partial confirmation, and the mitigation honestly — an examiner
  will like this more than a clean sweep.

## 5. AT-PGD vs AT-FGSM head-to-head

Paired at fixed (model, attack, ε) over 30 subsets, Holm-corrected within the defence family:

- **ResNet-18: AT-PGD clearly better** under every iterative/optimisation attack (PGD-8: 18.6 pp
  lower ASR; C&W: 53.40 vs 69.27; I-FGSM-8: 59.66 vs 72.84) and equivalent under FGSM (p = 1.0)
  and JSMA (p = 1.0).
- **VGG-16-BN: AT-PGD better under L∞ attacks** (PGD-8: 66.19 vs 71.34) **but worse under the
  budget-free attacks** — C&W 80.39 vs 74.13 and JSMA 83.72 vs 78.80 hit AT-PGD *harder* than
  AT-FGSM. The matched defence is not uniformly the better one on this architecture.
- **MobileNetV2: effectively a tie**, with AT-FGSM nominally ahead under PGD/C&W and one
  **unresolved contrast**: JSMA AT-FGSM vs AT-PGD is −5.19 pp, 95% CI [−11.12, +0.73],
  p_Holm = 0.084, d_z = −0.33. n = 30 gives only ~41% power at this effect size (n ≈ 76 needed
  for 80%). **Report as "a small difference the data cannot resolve", never as "no
  difference".**

## 6. The C&W anomaly — gradient masking made visible (`fig5`)

An unbounded minimum-norm attack cannot rationally succeed less often than an ε-bounded attack:
PGD-16/255 searches a strict subset of C&W's space. Yet:

| Cell class | C&W ASR − PGD-16 ASR |
|---|---|
| 3 baselines | −1.0 to −4.3 pp |
| 6 defended cells | **−14.8 to −50.9 pp** |

The two ranges do not overlap. On MobileNet AT-PGD, C&W succeeds on barely half the images PGD
flips (46.9% vs 94.6%).

- **It is not a budget artefact.** Re-runs at `max_iter = 200` (3.3× budget, ~3.2× wall-clock,
  `results_conv/iter200/`) moved ASR by at most +0.30 pp on the paired subsets, and one cell
  agreed to float32 epsilon. C&W is converged at `max_iter = 60`.
- **Interpretation:** adversarial training reshapes the loss surface in a way that defeats
  C&W's optimiser (margin-based objective, no random restarts) while leaving PGD's
  restart-driven search effective. This is a *gradient-masking-like failure of the test, not
  robustness of the model* — defended C&W numbers measure the attack, not the defence.
- **Methodological payoff (worth a paragraph in Ch.5):** the study's own instrument detected its
  own limitation because the attack suite is graded. With C&W alone, ResNet AT-PGD would report
  that 46.6% of originally-correct images resist attack; PGD-16/255 shows the true figure is
  ≤ 6.2%. A second, differently-constructed
  strong attack is not optional in robustness evaluation — this is the AutoAttack argument,
  derived from first principles in your own data.
- ❗ Consequently, **never quote defended C&W (or JSMA) ASR as a robustness measurement**; quote
  it as evidence about attack brittleness under defence. The planned defended `mean_l2`
  ("boundary moved several-fold") claim is **unavailable** — with ASR this far below 100% the
  minimum-norm interpretation collapses, and the stored perturbation sizes carry the
  wrong-reference-class issue besides (`RESULTS_MASTER.md` reading notes).

## 7. JSMA under defence: the variance problem gets worse

Per-subset ASR sd against defended checkpoints is 6.9–11.4 pp (vs 1.2–1.9 pp for C&W on the same
cells) — `fig6` shows the spread directly. MobileNet AT-FGSM JSMA spans 36.8–78.1% ASR across
subsets. This is the random-target policy interacting with hardened decision boundaries: when
n = 10, this cell's mean moved 55.9 → 63.6 as the sample grew to 30. All defended JSMA claims
should quote the interval; several defended JSMA CIs are wider than the effects being discussed.

## 8. Statistical notes

- 126 defence-family comparisons per model, Holm-corrected within pre-declared families. All but
  a handful are significant with |d_z| > 1; the exceptions are the genuinely informative cells:
  ResNet AT-FGSM ≈ AT-PGD under FGSM (§4), ResNet AT variants under JSMA (p = 1.0), MobileNet
  JSMA (§5), and the ceiling cells (test not applicable).
- Ceiling effects have moved: no defended cell reaches 100% ASR, so paired tests apply almost
  everywhere in the defended grid — the statistics are *more* informative after the defence than
  before it.
- **Single-seed caveat**: each defended checkpoint is one training run. Training-run variance is
  unbounded by this design (the planned 3-seed ResNet repetition was not run); say so wherever a
  defended-vs-defended difference of a few pp is interpreted.
