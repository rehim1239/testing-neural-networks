# Phase 2 Experimental Plan — completing the grid, and the adversarial-training study

Companion to `dissertation_chapter_plan.md` (Rob-confirmed scope: white-box evasion only)
and `Experimental_Design.docx`. This document covers what to run next, in what order, and why.

**Two decisions are settled up front, then justified in §2 and §3:**

1. **Do not add targeted attacks as a main experimental axis.** Run one bounded targeted
   *validity probe* instead (§3.4), and fix one reporting issue in the existing JSMA results.
2. **Do the adversarial-training study.** It is cheap on EuroSAT, it answers an RQ that is
   already in the chapter plan, and with the right diagnostics it is the strongest single
   contribution available to you.

---

## 1. Where the study actually stands

EuroSAT, 30 × 1,000-image subsets per cell, ε ∈ {2, 4, 8, 16}/255 for the L∞ attacks.

| Model | FGSM | I-FGSM | PGD | C&W | JSMA |
|---|---|---|---|---|---|
| ResNet-18 | done | done | done | done | done |
| VGG-16-BN | done | done | done | done | done |
| MobileNetV2 | done | done | done | **missing** | **missing** |

| Other component | State |
|---|---|
| CIFAR-10 control (RQ3) | Phase-0 pilot only — ResNet-18 × FGSM. 14 of 15 cells missing. |
| Adversarial training (RQ4) | Not started. `defences/` contains only `__init__.py`. |
| Significance analysis | Run for ResNet-18 only. `phase1_significance_effectsizes*.csv` has no model column. |
| Targeted attacks | Not run. `targeted=False` is hard-coded in all five wrappers. |

**The 3 × 5 EuroSAT grid is 13/15 complete.** Nothing new should be started before those two
MobileNetV2 cells land, because RQ2 ("which architecture is most robust, and does the ordering
hold across attacks") is not answerable from an incomplete factorial — you cannot claim a
robustness ordering holds across attacks while two of the five attacks are missing a model.

### 1.1 Blocking provenance issue — check this first

`results/tables/finetune_mobilenet_v2_eurosat.json` records **97.15%** clean accuracy, but the
attack sweeps measured **98.92% ± 0.25** on the same held-out partition. That is a >7σ gap.
The other two models agree with their manifests to well within noise (ResNet 95.81 vs 95.38,
VGG 98.43 vs 98.26).

The manifest therefore does not describe the checkpoint that was attacked. Before running
MobileNet C&W/JSMA, establish which checkpoint is on disk, re-run
`verify_environment.py --model mobilenet_v2`, and either regenerate the manifest or re-run the
three completed MobileNet sweeps against the correct checkpoint. If the wrong checkpoint was
attacked, all three existing MobileNet cells are invalid and RQ2 is built on sand.

---

## 2. Decision 1 — targeted attacks: no (with one exception)

### 2.1 Why not

- **It contradicts a threat model you have already fixed.** `Experimental_Design` §5.1 states
  "all attacks are run in the untargeted setting", and the chapter plan fixes Ch.3's threat
  model as "L∞-bounded, untargeted evasion — state it once, precisely". Adding a targeted axis
  means reopening Ch.3 and Ch.4 and re-deriving the metric.
- **It does not answer any of your research questions.** RQ1 is attack strength vs ε, RQ2 is
  architecture, RQ3 is domain transfer, RQ4 is defence recovery. Targeted ASR is a *different
  way of expressing the same measurement*, not a new question. You would be adding a fifth
  column to every table for no additional claim.
- **It is a scope problem, not a compute problem.** Targeted PGD costs the same per image as
  untargeted, so the compute is affordable. What you do not have is *words*: Ch.5 is 4,500
  words for four RQs. A fifth axis gets a paragraph, and Rob's rule is explicit — drop, don't
  leave thin.
- **It needs real code work.** `targeted=False` is hard-coded in all five wrapper classes and
  the runner has no path for passing target labels through the Spark task dict. Plumbing that
  properly, with a defensible target-selection policy, is a day of work plus re-validation.
- **The result is largely predictable.** Targeted ASR is bounded above by untargeted ASR and
  for a 10-class problem with strong iterative attacks it will sit near it. You would spend a
  chapter section confirming an inequality.

Compare that with adversarial training, which changes the *shape* of every curve you have
already measured and can invert the attack ordering. That is where the marginal effort belongs.

### 2.2 The one thing you must fix regardless

**Your JSMA results are already produced by an internally targeted attack, and this is not
currently disclosed.** ART's `SaliencyMapMethod` has no untargeted mode; `attacks/white_box/jsma.py`
calls `generate(x)` with no labels, which makes ART assign each image a **uniformly random
incorrect target class** (`art.utils.random_targets`), then measures success as "prediction ≠
true label".

Three consequences, all of which need a sentence in Ch.4:

1. It is a *random-target targeted* attack scored under an untargeted criterion — a defensible
   design, but it must be stated, not left implicit in a docstring.
2. It makes JSMA **strictly weaker** than a true untargeted JSMA, because the attack is pushed
   toward one arbitrary class rather than toward whichever class is nearest. This is almost
   certainly why JSMA tops out at 95.9% (VGG) / 97.3% (ResNet) ASR while PGD reaches 100%.
   Reported as-is, the number invites the wrong reading — that JSMA is a weaker attack family
   — when the real cause is the target policy.
3. Because the target is drawn at random per image per run, JSMA carries a source of variance
   the other four attacks do not. This shows up in your data: JSMA's per-subset adv-accuracy
   spans 0.4%–13.2% on VGG, far wider than any other attack. Say so where the JSMA CIs appear.

### 2.3 The bounded exception — a targeted validity probe (P3, optional)

If time remains after §3, run one small targeted experiment whose purpose is stated as a
**validity check on the untargeted results**, not as a research question:

| Element | Setting |
|---|---|
| Attack | PGD only (40 iters, step 1/255) |
| Models | All three |
| Budget | ε = 8/255 only (the reference point) |
| Target policy | **Least-likely class**: `argmin` of the clean logits, per image |
| Metric | Targeted ASR (fraction pushed into *that specific* class) vs untargeted ASR |
| Protocol | Same 30 subset seeds, so it pairs with the existing PGD cells |
| Cost | ~15 min total across all three models |

**What it buys you:** one paragraph in Ch.5 establishing that your untargeted ASR is not
inflated by trivial confusions between semantically adjacent EuroSAT classes
(PermanentCrop ↔ AnnualCrop, HerbaceousVegetation ↔ Pasture). If PGD can drive images into
their *least likely* class at 8/255, the attack is genuinely controlling the model, not just
nudging it over the nearest boundary. On a satellite-imagery dataset with a fraud/surveillance
motivation, that is also the more threat-realistic framing — an attacker usually wants a
*specific* misclassification, not any error.

Present it in Ch.4 as a sub-section of the protocol ("targeted probe"), not as an RQ.

---

## 3. Priority queue

Ordered by "what breaks a claim you have already committed to" first.

| P | Work | Answers | Wall-clock | Blocks |
|---|---|---|---|---|
| **P0a** | Resolve the MobileNet checkpoint provenance issue (§1.1) | validity of RQ2 | ~1 h | everything |
| **P0b** | MobileNetV2 × C&W and × JSMA | completes RQ1/RQ2 factorial | ~10.6 h | RQ2 |
| **P0c** | `analyse_significance.py --model {vgg16_bn, mobilenet_v2}` + a model column in the output | RQ1/RQ2 stats | minutes | Ch.5 |
| **P1** | **Adversarial-training study** (§4) | RQ4 | ~35 h + ~3 h training | Ch.5 §RQ4 |
| **P2** | CIFAR-10 control, 3 models × 5 attacks | RQ3 | ~10 h (32×32 is ~4× cheaper) | RQ3 |
| **P3** | Targeted probe (§2.3); AutoAttack upper bound | validity | ~1 h | nothing |

### 3.1 A note on P1 vs P2

Rob deprioritised defences relative to attacks, and the chapter plan puts RQ3 (CIFAR-10
transfer) ahead of RQ4 (defence). This plan reverses that, for three reasons, and **the reversal
is worth one email to Rob rather than a unilateral decision**:

- Adversarial training on EuroSAT is unusually cheap. Your standard fine-tune takes 1.3–3.8 min;
  PGD-7 adversarial training is ~8× that, so **every defended model trains in under an hour**.
  The expensive part is re-evaluating C&W/JSMA, and §4.6 gives a principled way to cut that.
- RQ4 produces a genuinely novel result; RQ3 produces a sanity check. "Does the FGSM <
  I-FGSM < PGD < C&W ordering survive a defence" is a real contribution to the
  attacks-as-testing framing. "Do CIFAR-10 conclusions transfer" is valuable but is
  confirmatory by design.
- If time runs out, an incomplete CIFAR-10 grid can be honestly reported as a partial control
  in one paragraph. An incomplete defence study cannot be reported at all.

If Rob prefers the original order, swap P1 and P2 — nothing else in this plan changes.

---

## 4. The adversarial-training study (RQ4)

### 4.1 Research question, operationalised

> **RQ4.** How much robustness does adversarial training recover on EuroSAT, at what cost to
> clean accuracy, and **does the attack-strength ordering established in RQ1 still hold once
> the model has been hardened?**

The second clause is the important one and is what lifts this above "we applied a defence".
Your whole framing is *adversarial attacks as a software testing methodology*. A test suite is
only useful if it stays informative on the system it is meant to test. Adversarial training is
the natural place to show that **weak tests stop being informative first** — that FGSM, which
looks like a reasonable robustness probe on an undefended model, becomes actively misleading on
a defended one. That is a testing claim, not just a security claim.

### 4.2 What to train

Three defended variants per architecture. The second is not optional — it carries the headline
result.

| Variant | Inner attack | Cost vs standard | Why it is in the study |
|---|---|---|---|
| **AT-PGD** | PGD-7, ε = 4/255, step 1/255, random start | ~8× | The matched defence (Madry et al. 2018). The main RQ4 result. |
| **AT-FGSM** | FGSM, ε = 4/255 | ~2× | **The diagnostic.** Expected to catastrophically overfit: high measured robustness under FGSM, near-total collapse under PGD/C&W. Direct evidence that a weak test certifies a model a strong test rejects. |
| *(baseline)* | none | 1× | Already have it — the standard fine-tuned checkpoints. |

**Training budget recalibrated 8/255 → 4/255.** This table originally specified the
CIFAR-10-standard 8/255. C&W's mean L∞ on the baseline checkpoints puts EuroSAT's decision
margin at 2.5–3.4/255 (resnet18 0.0097, mobilenet_v2 0.0103, vgg16_bn 0.0133), so 8/255 is
2.4–3.2× the natural margin. Training there collapsed clean accuracy — on resnet18, to 52.6%
(AT-FGSM) and 55.9% (AT-PGD) against a 95.8% baseline; vgg16_bn AT-FGSM fell furthest, to
43.8%. That also halves the ASR denominator, making baseline-vs-defended ASR a comparison
between different subpopulations. At 4/255 the same checkpoints retain 70.5–84.1% clean
accuracy. The 8/255 checkpoints are kept as `*_eps8_*` for this calibration argument.

Note that the **evaluation** grid is unchanged at ε ∈ {2, 4, 8, 16}/255 with 8/255 as the
reference point, so robustness is reported both inside and outside the training budget — the
two uses of "8/255" in this document are different quantities.

Train all three architectures × two defended variants = **6 defended checkpoints**, plus 3
baselines you already hold. At ~8× and ~2× of a 1.3–3.8 min fine-tune, that is well under
3 hours of GPU time even at doubled epochs.

### 4.3 Training protocol

Keep the shared-recipe principle from `Experimental_Design` §3.1 — one recipe across all three
backbones, so architecture stays the only varying factor. Changes relative to the standard recipe:

- **Epochs 15 → 30.** Adversarial training converges more slowly. State this as a deliberate,
  declared deviation, not a silent one.
- **Carve a robust-validation split from the training partition** — 10% of the 21,600 train
  images, stratified, fixed seed. **The 5,400-image test partition must not be touched**, or
  checkpoint selection leaks into every number in Ch.5.
- **Select the best-robust checkpoint, not the last epoch.** Evaluate PGD-10 robust accuracy on
  the robust-validation split each epoch and keep the argmax. This guards against robust
  overfitting (Rice, Wong & Kolter 2020), which is well documented and which an examiner may
  ask about. Record the selected epoch for every model.
- Everything else unchanged: SGD, lr 0.01, momentum 0.9, weight decay 5e-4, cosine schedule,
  same augmentation, seed 42.
- Attacks during training operate in the same `[0,1]` pixel space as the evaluation attacks,
  with normalisation inside the model wrapper. Any mismatch here silently trains against the
  wrong budget.

**Training variance.** One checkpoint per (model, variant) does not capture training-run
variance. Handle it exactly the way `Experimental_Design` §4.2 already handles the analogous
backdoor problem: **retrain the reference model (ResNet-18) at 3 seeds** to bound the effect,
train the other five at a single seed, and state the asymmetry plainly where those results
appear. Three extra ResNet AT runs cost ~35 min.

### 4.4 Evaluation protocol

Re-run the **full five-attack sweep** against every defended checkpoint, **reusing the same 30
subset seeds**. This is what makes every defended-vs-undefended comparison paired, which is
where your statistical power comes from — the same reason your existing ε-vs-ε comparisons are
paired.

Grid: 3 architectures × 3 variants (baseline, AT-PGD, AT-FGSM) × 5 attacks × {4 ε for L∞
attacks, 1 cell each for C&W/JSMA}.

Add **one diagnostic-only budget, ε = 32/255**, for FGSM/I-FGSM/PGD on defended models. It does
not go in the main ε sweep (it is far outside the perceptibility range you have argued for) —
it exists solely for the masking check in §4.5.

### 4.5 Metrics

Keep all four existing evasion metrics. Add three.

- **Robustness recovery**, in percentage points: defended robust accuracy − baseline robust
  accuracy, per (attack, ε), with a paired CI.
- **Clean-accuracy cost**: baseline clean accuracy − defended clean accuracy. Report as an
  explicit trade-off curve (clean acc on one axis, PGD-8/255 robust acc on the other, nine
  points). This one figure carries most of RQ4.
- **Minimum-perturbation radius** — C&W's `mean_l2` at fixed ~100% ASR. This is the cleanest
  single robustness number in your whole dissertation and you already collect it. Because C&W
  minimises L2 rather than working to a fixed budget, `mean_l2` on a defended model is a direct,
  budget-free measurement of *how much further the decision boundary moved*. On the undefended
  models it is 0.145 (ResNet) and 0.149 (VGG); if AT-PGD works, expect it to grow several-fold.
  Report it as the headline robustness metric alongside robust accuracy, and note that it needs
  no ε grid at all — a genuinely useful methodological point for the testing framing.

### 4.6 Gradient-masking diagnostics — the rigour multiplier

Adversarial training is where robustness results most often turn out to be evaluation artefacts.
`Experimental_Design` §5.3 already commits to two checks; extend to six. Run all of these on
every defended checkpoint and report the results as a table. **A defence that fails any of them
must be reported as showing gradient masking, not robustness** — and finding masking is a
perfectly good result, especially for AT-FGSM where you expect it.

| # | Check | Pass criterion | Failure means |
|---|---|---|---|
| D1 | PGD vs FGSM at matched ε | PGD robust acc ≤ FGSM robust acc, every ε | masking |
| D2 | Very large budget (ε = 32/255) | robust acc → ~0 | masking |
| D3 | **PGD step curve**: robust acc vs {1, 2, 5, 10, 20, 40, 100} steps at ε = 8/255 | plateaus by ~40 steps | under-optimised attack, robustness overstated |
| D4 | **PGD random restarts**: 1 vs 5 vs 10 at ε = 8/255 | ≤ ~1–2 pp gain from restarts | loss surface is deceptive; single-restart PGD overstates robustness |
| D5 | **Unbounded C&W** | still reaches ~100% ASR, with larger `mean_l2` | if ASR drops well below 100%, that is masking — a minimum-norm attack with no budget should always succeed |
| D6 | **Transfer check**: adversarial examples crafted on the *undefended* model, evaluated on the defended one | white-box attack strictly stronger than transfer | if transfer beats white-box, the white-box gradients are broken |

D3, D4 and D5 are cheap (PGD and C&W on one model at one ε) and are exactly what a careful
examiner looks for. D6 costs nothing extra — you already have the undefended checkpoints, and
because it is a diagnostic rather than a research question it does not violate the white-box-only
scope; say so in one sentence.

**Budget control for C&W/JSMA on defended models.** Nine full sweeps is more C&W than you want
to pay for. Use `n_repeats = 30` for FGSM/I-FGSM/PGD (minutes each) and `n_repeats = 10` for
C&W and JSMA on the defended models. This is defensible: C&W's per-subset ASR standard
deviation is 0.003–0.004, so 10 subsets already give a tight interval. Declare it as a
deliberate, budget-driven asymmetry — the same move your design document already makes for the
backdoor experiments. Keep 30 repeats for the *baseline* C&W/JSMA cells you already have, and
note that the defended-model intervals are correspondingly wider.

### 4.7 Statistical protocol

No change of method, one addition. Extend `analyse_significance.py` with a **`defence` family**
alongside the existing `budget` and `attack` families:

- Paired comparisons of baseline vs AT-PGD vs AT-FGSM at fixed (model, attack, ε), over the 30
  shared subsets.
- Paired t-test where the differences are roughly normal; Wilcoxon signed-rank where not.
- Holm–Bonferroni within family; report the corrected threshold.
- Cohen's d_z and Hedges' g_z next to every p-value.

Two things to watch, both of which will bite here:

- **Ceiling effects.** PGD reaches exactly 1.0000 ASR on undefended models at several ε, giving
  zero variance. Paired tests against a zero-variance vector are undefined. Handle this
  explicitly — report as "ASR = 1.000, test not applicable" rather than letting the script emit
  a degenerate statistic.
- **The number of tests grows fast.** With 3 models × 3 variants × 5 attacks you can easily
  generate hundreds of comparisons. Decide the comparison families *before* running the analysis
  and state them in Ch.4, or Holm correction across an unprincipled set will destroy your power.

### 4.8 Expectations, registered in advance

Your design document already does this and it is good practice — write the expectations down
before running, so departures get looked at rather than rationalised.

- AT-PGD clean accuracy drops **2–6 pp** (from 95.4/98.3/98.9%). EuroSAT's classes are
  texturally distinctive, so expect the smaller end of the usual CIFAR-10 penalty.
- AT-PGD robust accuracy at ε = 8/255 under PGD: **40–70%**, up from 0.7–2.7%.
- AT-FGSM shows **high FGSM robustness (>60%) but PGD robust accuracy near zero** — catastrophic
  overfitting. This is the expected, and desired, result.
- C&W `mean_l2` grows **3–10×** on AT-PGD models, while ASR stays near 100%.
- **The attack-strength gap widens.** The FGSM-to-PGD robust-accuracy gap is currently 20–40 pp
  on undefended models; on AT-PGD models expect it to widen further. If so, that is your central
  RQ4 finding: *the stronger the model, the more the choice of test attack matters* — a weak
  test suite degrades in usefulness exactly when you most need it.
- The architecture ordering from RQ2 **may invert** after AT. VGG-16-BN is currently the most
  FGSM-brittle but has 12× ResNet's parameters; capacity is known to help adversarial training
  disproportionately. Worth watching, not worth predicting.

---

## 5. Compute budget

Measured throughputs (EuroSAT 64×64, A100, batch 128; MobileNet C&W/JSMA extrapolated from its
PGD ratio):

| | FGSM | I-FGSM | PGD | C&W | JSMA | full sweep |
|---|---|---|---|---|---|---|
| ResNet-18 | 4658 img/s | 991 | 292 | 0.750 | 4.06 | **7.8 h** |
| VGG-16-BN | 1966 | 284 | 74.6 | 0.287 | 1.61 | **20.3 h** |
| MobileNetV2 | 2905 | 572 | 141.6 | ~0.54 est | ~2.9 est | **10.9 h** |

(C&W assumed on 2 GPUs as in `cw_run.slurm`; everything else 1 GPU.)

| Item | Estimate |
|---|---|
| P0b — MobileNet C&W + JSMA | 10.6 h |
| P1 — train 6 defended checkpoints (+3 ResNet seeds) | ~3 h |
| P1 — evaluate 6 defended checkpoints (C&W/JSMA at n=10) | ~25 h |
| P1 — diagnostics D2–D6 | ~4 h |
| P2 — CIFAR-10 control, 3 × 5 | ~10 h |
| P3 — targeted probe | ~0.3 h |
| **Total** | **~53 h** wall-clock, comfortably parallel across jobs |

Two scheduling notes from the completed runs:

- VGG C&W took **15.6 h against an 18.5 h wall limit**. MobileNet C&W is estimated at 7.7 h on
  2 GPUs, but the estimate is extrapolated — request the full 18.5 h, and checkpoint per subset
  so a timeout is recoverable.
- On both C&W jobs, `cuda:0` ran 12–15% slower than `cuda:1` (3954 s vs 3527 s per subset on
  VGG). Consistent across models, so it does not bias comparisons, but it means the 2-GPU
  speed-up is ~1.87×, not 2×. Budget accordingly.

---

## 6. Repository work items

1. **Log the GPU model.** Add `nvidia-smi --query-gpu=name --format=csv,noheader` to every
   SLURM preamble and record it in `raw.csv` next to `executor_device`. Right now you cannot
   prove the ResNet and VGG sweeps ran on the same hardware — the ResNet jobs predate the
   `--gres=gpu:a100:N` pinning, and the script comments disagree about whether partition `gpu`
   is A100-only or pooled. This does not affect any accuracy result, but it does affect every
   runtime comparison, and runtime is one of your declared metrics.
2. **Reconcile `config.yaml` with what actually ran.** The SLURM scripts override C&W to
   `max_iter=60` (config says 100) and force `batch_size=128` for all attacks (config says 32
   for C&W/JSMA, 64 for PGD). Both models used identical overrides so the comparisons are valid,
   but **Ch.4 must report 60/9/128**. Easiest fix: have the runner dump the effective, fully
   resolved attack config into the results directory per run.
3. **Add a `model` column** to `analyse_significance.py`'s output and suffix the filenames, so
   the three models' analyses do not overwrite one another.
4. **Plumb `targeted` through** the five wrapper classes and the Spark task dict — needed for
   §2.3, and cheap to do while the code is open.
5. **`defences/adversarial_training.py`** — currently absent. Build it on top of
   `finetune_eurosat.py` so the shared recipe is genuinely shared rather than reimplemented.
6. **Reconcile the two design documents.** `Experimental_Design.pdf` still describes Square
   Attack, four backdoor attacks, and a backdoor RQ3 — all dropped. It also states C&W at 100
   iterations. The chapter plan supersedes it. Regenerate it before it is cited.
7. **Minor:** `results/phase1_fgsm_ifgsm_analysis.md` reports ResNet clean accuracy as 96.04%;
   the manifest says 95.81% and the sweeps 95.38%. Track down which is the full-partition number
   and make them agree.

---

## 7. Drop rules

Rob's rule is drop, don't leave thin. Decide in advance, in this order:

1. **If P0b cannot complete**, drop MobileNetV2 from the dissertation entirely and present a
   2-model study. Do not present a 3-model study with two holes in the grid.
2. **If P1 cannot complete for all three architectures**, run it on ResNet-18 only, declare
   ResNet-18 the reference model for RQ4, and say so. A single-architecture defence study is
   respectable; a two-of-three study invites the question of why the third is missing.
3. **If P1 must shrink further**, drop AT-FGSM before AT-PGD — but note you would be dropping
   the more interesting result. Preferred alternative: keep both variants and drop the CIFAR-10
   control (P2) instead, reporting RQ3 as future work.
4. **If P2 cannot complete**, drop RQ3 and move CIFAR-10 to future work alongside the black-box
   and backdoor quadrants. Do not report a partial CIFAR-10 grid as a control.
5. **P3 is genuinely optional.** It is a nice-to-have paragraph, never a chapter.
