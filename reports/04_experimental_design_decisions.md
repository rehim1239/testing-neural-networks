# Experimental-design decisions — the choices behind Chapter 4, with justifications

Not a draft of the chapter: this is the inventory of **decisions you made, why, and where the
evidence lives**, keyed to your 4.1–4.10 outline. Pure facts (dataset statistics, licence text)
are skipped. ⚑ marks places where the chapter outline as written does not match what actually
ran — fix the outline, not the data.

Sources: `config/config.yaml` (heavily annotated with rationale), the attack wrappers in
`attacks/white_box/`, `defences/adversarial_training.py`, `models/model_loader.py`,
`utils/datasets.py`, `utils/repeated_sampling.py`, the SLURM scripts, and the calibration runs
retained under `results/resnet18/cw/tables/runs/` and `results_conv/iter200/`.

---

## 4.1 Overview of the experimental protocol

- **Five attacks, chosen to span three mechanistic families** (budget-constrained ℓ∞ one-step →
  iterative → iterative+random-start; minimum-perturbation ℓ₂; sparse ℓ₀), so "attack strength"
  is a graded instrument rather than a list. The families structure is also your 4.5 layout.
- ⚑ **The run matrix is 3 architectures × 3 variants × 5 attacks, not × 2 variants.** There are
  *two* hardened variants per architecture — AT-PGD (the matched defence) and AT-FGSM (a
  deliberate diagnostic, expected to overfit to its own attack) — six hardened models, not
  three. If 4.1 and 4.7 count only AT-PGD, your sharpest result (AT-FGSM passing the weak test
  and failing the strong one on ResNet-18) has no home. Run count for the diagram:
  3 arch × 3 variants × (3 ℓ∞ attacks × 4 ε + C&W + JSMA) × 30 resamples = **3,780 subset-runs**
  (3,780,000 attacked images).
- **Identical attack protocol and identical 30 subsets re-applied to the hardened models** —
  a deliberate design decision (not convenience): it makes every baseline-vs-defended
  comparison paired, which is where the statistical power comes from.

## 4.2 Threat model and tester capability

- **Untargeted for FGSM/I-FGSM/PGD/C&W; JSMA is internally targeted with a
  *random-other* target class** — ART's `SaliencyMapMethod` has no untargeted mode. ⚑ Name the
  rule as **uniformly random incorrect class**, not "next-most-likely". Two sub-decisions worth
  a sentence each:
  - The target is drawn as a random class **differing from the *true* label**, not from the
    model's prediction (ART's default). Rationale: with prediction-derived targets, an
    already-misclassified image may legally be driven back onto its *correct* class and then
    scores as "robust" (`attacks/white_box/jsma.py` docstring).
  - Success is still scored under the untargeted criterion (prediction ≠ true label), making
    JSMA an "untargeted-equivalent" attack — strictly weaker than true untargeted JSMA. This
    must be disclosed wherever JSMA appears.
- **True labels are passed to every attack.** Left unset, ART substitutes
  `y = predict(x)` (its anti-label-leaking default), which pushes already-misclassified images
  *away from the wrong class* — often onto the right one. Measured cost of the default on
  `resnet18_at_pgd_eps4`: 36.9% of misclassified images "recovered", inflating adversarial
  accuracy by 12.9 pp (`attacks/white_box/pgd.py` docstring). Harmless at 98% clean accuracy,
  badly misleading at 70% — which is why the defended models forced this decision.
- **All perturbations clipped to [0,1]** inside every wrapper — valid-image constraint holds by
  construction, no post-hoc clipping step to describe.

## 4.3 Dataset — the decisions only

- **Split: 80/20 stratified, fixed once with seed 42 and reused by every experiment**
  (`utils/datasets.py:_eurosat_stratified_split`). EuroSAT ships no official split; fixing one
  seed-recorded split is what makes all downstream numbers commensurable — and the point where
  comparability with other papers' EuroSAT numbers ends.
- **Attacks operate at native 64×64, no upsampling to 224.** Rationale: ε is defined per pixel,
  so resolution changes the semantics of the budget; native resolution keeps 8/255 meaning what
  it says and keeps JSMA's per-pixel search space honest (12,288 features). The timm backbones
  accept 64×64 directly.
- **Normalisation lives inside the model as a wrapper layer; attacks work in raw [0,1] pixel
  space.** Rationale: a single ε is then identical across models with different normalisation
  statistics, and training-time and evaluation-time budgets are guaranteed to be the same
  quantity (`config.yaml` defences comment; `NormalizedModel` in
  `defences/adversarial_training.py`).
- **Augmentation: horizontal + vertical flips and 90° rotation, fine-tuning only.** Justified
  domain-specifically: satellite tiles are nadir views with no canonical "up", so these are
  label-preserving. The evaluation transform is `ToTensor()` only — attacks always see
  unaugmented images.

## 4.4 Models under test

- ⚑ **Checkpoint provenance is timm, not torchvision.** ImageNet-pretrained backbones via
  `timm.create_model(name, pretrained=True)` with identifiers `resnet18`, `vgg16_bn`,
  `mobilenetv2_100` (`models/model_loader.py:_EUROSAT_TIMM_NAMES`). Cite timm and pin the
  version rather than quoting torchvision weight enums.
- **Full-network fine-tuning, nothing frozen; only the head is replaced** (fresh 10-way
  classifier via `num_classes=10`). Rationale: the ImageNet→satellite domain gap is large
  enough that frozen features would confound the architecture comparison with transferability
  differences.
- **One shared recipe across all three backbones** — SGD, lr 0.01, momentum 0.9, weight decay
  5e-4, cosine annealing, 15 epochs, batch 64, seed 42, augmentation as above. This is a design
  decision, not a tuning outcome: with the recipe held constant, architecture is the only
  varying factor, at the acknowledged cost that no model gets an individually-tuned optimum.
- **Clean checkpoints are last-epoch** (no selection criterion; the manifests record
  `epochs: 15` only). Defensible because clean fine-tuning has no robust-overfitting analogue —
  but state it, since 4.7 *does* use checkpoint selection and the asymmetry needs one sentence.
- Baseline clean accuracies for the tables: **95.38 / 98.26 / 96.97%** (ResNet-18 / VGG-16-BN /
  MobileNetV2, measured over the same 30 subsets the attacks use).

## 4.5 White-box attack configurations

All ART (`adversarial-robustness-toolbox[pytorch] ≥ 1.17`); effective parameters below are the
ones that actually ran (SLURM overrides supersede early config values — see 4.9).

- **FGSM**: single step, batch 128. Nothing else to decide.
- **I-FGSM**: 10 iterations, **step = ε/10** — the budget spent evenly across iterations
  (Kurakin et al. convention), no random start. Its role in the design is to isolate the value
  of *iteration* (vs FGSM) with the random start then isolated by PGD.
- **PGD**: **40 iterations, step 1/255 (fixed, not ε-proportional), 1 random restart,
  batch 128.** Fixed step means the step:budget ratio varies across ε (10:1 at 2/255 down to
  1:16 at 16/255) — declare it; the alternative (ε/4 steps) would conflate step size with
  budget. Single restart is a compute decision; restarts are known to add ≤1–2 pp.
  ⚑ Outline says "iterations at 10/20/50" — no iteration sweep was run; PGD-40 is the single
  production setting.
- **C&W**: κ = 0, learning rate 0.01, initial c = 0.01, **binary-search steps 9** (the original
  Carlini–Wagner reference implementation's value — deliberately *not* ART's default 10),
  **max_iter 60**. The 60 is the decision you asked about, and it has a two-stage evidence
  trail worth reporting as a calibration procedure:
  1. **Iteration ladder** (`results/resnet18/cw/tables/runs/`): probes at 30/60/100 iterations.
     Paired on the same two subsets, 60 → 100 moved ASR by +0.16 pp (98.22 → 98.37%) and
     mean L2 by −0.4%, for **1.67× the wall-clock** (1,301 → 2,172 s per 1,000-image subset).
  2. **Convergence re-check** (`results_conv/iter200/`): three cells re-run at max_iter 200
     (3.33× budget, 3.1–3.4× wall-clock) moved ASR by at most +0.30 pp; one cell agreed to
     float32 epsilon (1.6×10⁻⁶).
  So 60 iterations is converged on this dataset; the paper's 1,000 (or even 100) buys nothing
  but GPU-hours — at ~0.3–0.75 img/s, C&W is already the cost ceiling of the whole study.
  Note the total optimisation budget is `binary_search_steps × max_iter` = 540 steps/batch, so
  these two knobs trade off jointly.
- **JSMA**: θ = 0.1 (per-pixel push per step), **γ = 0.1** (≤10% of pixels touchable),
  batch 32, random-other target rule (4.2). γ = 0.1 was validated in a pilot before committing:
  it already yields **98.84% ASR at 0.56 s/image**, near-ceiling; unconstrained γ = 1.0 risks
  up to ~6,144 iterations for a hard image on 64×64×3 inputs (`config.yaml` jsma comment).
- **Uniform batch size 128 across attacks** (SLURM-enforced), chosen for A100 throughput;
  batch size does not affect any per-image attack result, only scheduling.

## 4.6 Perturbation budgets and sampling protocol

- **ε ∈ {2,4,8,16}/255, geometric spacing, 8/255 as reference** — the community-standard
  reference point, with one budget below-ish and one above the models' natural margin as later
  measured by C&W (≈2.5–3.4/255), so the grid brackets the interesting region.
- **C&W's "budget" is its 9-step binary search over c from 0.01** — it needs no ε grid; its
  output (minimum-norm distortion) is a measurement, not a success/failure at a budget. This is
  the "three axes, methodological comparability not mathematical equivalence" sentence, and it
  is true of the data.
- ⚑ **No γ sweep for JSMA was run** — γ = 0.1 is a single validated setting (4.5). Rewrite the
  4.6 bullet accordingly ("a fixed γ, pilot-validated" rather than "a γ sweep").
- **Subsets: 1,000 images × 30 resamples.** 1,000 is the compute compromise (C&W at
  0.3–0.75 img/s makes the full 5,400-image partition × repeats unaffordable).
- **Why 30 repetitions** — three reasons to state:
  1. **A single measurement per cell confounds the quantity of interest with the sampling
     noise of whichever subset happened to be used** (`utils/repeated_sampling.py` docstring) —
     repetition is what separates them and is what "testing more deeply" buys.
  2. **n = 30 is the conventional smallest n at which the paired t-test on the differences is
     trustworthy** (t-distribution ≈ normal; the normality assumption is on the 30 paired
     differences, checked per comparison — see the protocol below), while staying affordable:
     attack cost scales linearly with repeats, and C&W already costs ~20 min per subset.
  3. **Empirically it is enough almost everywhere**: CI widths are fractions of a pp for the
     stable attacks. The one documented exception proves the choice was load-bearing — the
     MobileNet JSMA AT-FGSM-vs-AT-PGD contrast stays unresolved at n = 30 (p = 0.084, would
     need n ≈ 76 for 80% power at that effect size), and is reported as unresolved rather
     than inflated.
- **Statistical protocol applied to the 30 subsets** (`utils/stats.py`,
  `experiments/phase1_whitebox/analyse_significance.py`) — the full chain, in order:
  1. **Per-cell summary**: mean ± SD over the 30 subsets with a 95% CI — **t-interval when a
     Shapiro–Wilk test does not reject normality of the subset values, percentile bootstrap
     (10,000 resamples) otherwise**; the method actually used is recorded per column in
     `summary.csv` (`*_ci_method`), so every quoted interval is traceable.
  2. **Pairing is verified, not assumed**: the analysis script checks subset seeds match
     across the cells being compared and *aborts* on mismatch rather than falling back to an
     unpaired test. Prefix-stable seed derivation means a shorter run pairs exactly with the
     first k subsets of a longer one.
  3. **Omnibus before pairwise**: a **Friedman test** (non-parametric repeated-measures ANOVA)
     across ≥3 configurations on the same subsets; a significant omnibus licenses the pairwise
     comparisons (`friedman_omnibus`, output in the `..._omnibus_...` CSVs).
  4. **Pairwise: paired t-test and Wilcoxon signed-rank, both computed and both reported.**
     The t-test is primary (more power at n = 30); Wilcoxon is the robustness companion for
     differences that are non-normal. Agreement between them is itself reported.
  5. **Holm–Bonferroni correction within four pre-declared families** — `budget` (ε vs ε
     within an attack), `attack` (attack vs attack at fixed ε), `minimal` (C&W vs JSMA, no
     shared budget), `defence` (baseline vs hardened at fixed attack, ε) — with
     variant-suffixed families kept separate. Families were declared before analysis; pooling
     unrelated comparisons into one correction would only cost power.
  6. **Effect sizes next to every p-value**: Cohen's d_z and Hedges' g_z (small-sample
     corrected) for the t-test; rank-biserial correlation and probability of superiority for
     Wilcoxon. Rationale: at n = 30 with tight pairing, p-values saturate — the effect size is
     what says whether a gap *matters*.
  7. **Degenerate cells handled by rule, not by accident**: zero-variance paired differences
     (e.g. ASR pinned at 1.0000 in both cells) get `test_applicable = False` and are reported
     as "at ceiling, test not applicable".
  8. **Metric-specific guard**: for bounded attacks, `mean_l2` differences barely vary across
     subsets (the norm is fixed by ε), so d_z explodes meaninglessly — those rows quote
     mean_diff + CI instead; the `minimal` family uses `mean_l2_success` (successful,
     originally-correct images only), because plain mean_l2 is diluted ~2.5× on defended
     models by images the attack never had to move.
- **Seed scheme**: subset seeds derived from master seed 42 via a prefix-stable RNG
  (`utils/repeated_sampling.py:derive_subset_seeds`), so a 30-subset run can be sharded into
  offset runs (0/10/20) that reproduce *exactly the same subsets in the same order* — this is
  how the long C&W/JSMA sweeps were split across jobs without breaking pairing.
- **The same 30 subsets are reused across every architecture, variant, attack and ε — every
  comparison in the dissertation is paired.** Say it outright as a design strength; it is why
  effect sizes are reported as d_z (paired) throughout.
- ⚑ **The subsets themselves are uniform random draws (without replacement) from the
  stratified test pool — they are not individually re-stratified by class**
  (`make_repeated_subsets`). Write "drawn from the class-stratified held-out pool,
  approximately class-balanced", not "stratified subsets".

## 4.7 Adversarial training

- ⚑ Six hardened models, not three (see 4.1): **AT-PGD** (matched defence, Madry) and
  **AT-FGSM** (diagnostic, included *because* it is expected to fail interestingly — its role
  is to show a weak generating attack producing a model that a weak test certifies and a
  strong test rejects). Framing AT-FGSM as a pre-registered diagnostic is what turns its
  result into a finding.
- **Training starts from ImageNet weights, not from the clean fine-tuned checkpoint**
  (`build_eurosat_architecture` in `defences/adversarial_training.py`). Rationale: the defended
  models follow the *same shared recipe* as the baselines with only the inner attack added, so
  baseline-vs-defended differences are attributable to adversarial training alone rather than
  to a warm-start schedule the baselines never had.
- **Batches are 100% adversarial, generated on the fly** (Madry-style; loss is computed on
  `x_adv` only, no clean/adv mixing — `adversarial_training.py` train loop). One subtle
  documented choice: the model is put in **eval mode during example generation** (frozen
  BatchNorm statistics), then train mode for the update.
- **Inner attack**: AT-PGD = PGD-7, step 1/255, random start; AT-FGSM = single-step FGSM; both
  at **ε = 4/255**.
- **The 4/255 training budget is a calibrated decision, and the calibration is your strongest
  methodological paragraph.** The CIFAR-10-standard 8/255 was tried first and rejected on
  evidence: C&W's mean-L∞ puts EuroSAT's natural decision margin at 2.46–3.37/255 per model, so
  8/255 is 2.4–3.2× the margin — and training there collapsed clean accuracy (ResNet-18: 52.6%
  AT-FGSM / 55.9% AT-PGD vs a 95.8% baseline), which also halves the ASR denominator and turns
  baseline-vs-defended ASR into a comparison between different subpopulations. The ε = 8/255
  checkpoints are retained (`*_eps8_*`) purely as evidence for this argument. At 4/255 clean
  accuracy holds at 70.5–84.1%. Evaluation still sweeps 2–16/255 — training-ε and
  evaluation-ε are different quantities; say so once.
- **30 epochs (2× the clean recipe) — a declared deviation** (AT converges more slowly), with
  everything else in the recipe unchanged.
- **Best-robust checkpoint selection, not last epoch**: PGD-10 robust accuracy at the training
  budget, evaluated per epoch on a **stratified 10% robust-validation split carved from the
  21,600 training images** — the 5,400-image test partition is never touched, so checkpoint
  selection cannot leak into any reported number. Justify via Rice et al. (robust overfitting)
  and Wong et al. (catastrophic overfitting); the data vindicates it — VGG AT-FGSM peaked at
  epoch 8 of 30, and last-epoch selection would have shipped a degraded checkpoint. Selected
  epochs to report: R18 21/17, VGG 29/8, MNv2 28/19 (AT-PGD/AT-FGSM).
- **Prior expectation to state in 4.7** (so Chapter 6 reads as confirmation, not surprise):
  PGD-AT is ℓ∞-specific; generalisation to C&W (ℓ₂) is uncertain and to JSMA (ℓ₀) less likely
  still. The measured outcome — defended C&W ASR *collapsing below bounded PGD* — is then
  interpretable against a registered prior.

## 4.8 Evaluation metrics

- **ASR is conditioned on initially-correct images** — with the true-label protocol from 4.2
  as the enabling decision. For JSMA state explicitly that despite internal targeting, success
  is scored under the *untargeted* criterion (any misclassification), i.e. there is **no
  separate targeted-success metric** in the results. ⚑ Adjust the 4.8 bullet that promises
  "target-class success stated separately" — that number was never collected.
- **adv_acc on nine JSMA cells is derived** as `clean_acc × (1 − ASR)` (recorded per-row in
  `adv_acc_source`) — those cells were measured before the true-label correction; ASR itself is
  unaffected by construction. Prefer ASR when quoting JSMA.
- **Distortion metrics are restricted to successful adversarial examples** (deliberate: a
  failed attack's distortion is not a perturbation "needed" for success). ⚑ The recorded
  companion metric is **mean ℓ₂** (with CI), not median; and the stored C&W/JSMA distortions
  carry a known caveat — for originally-misclassified images they were optimised against the
  wrong reference class, so the repo policy is to quote them as indicative pending re-run.
  Decide now whether 4.8 promises them at all; if yes, promise them with the caveat.
- **Clean-accuracy cost defined baseline − hardened** (positive = cost): matches how
  the results tables are already built.
- **Reporting convention**: mean ± SD *and* a 95% CI over the 30 resamples; the CI method is
  chosen per cell (t-interval, or bootstrap when the subset distribution is visibly non-normal
  or degenerate) and **recorded per column in `summary.csv`** (`*_ci_method`). Zero-variance
  ceiling cells (ASR = 1.0000 exactly) are reported as "at ceiling, test not applicable" —
  a pre-declared honesty rule, since paired tests are undefined there.

## 4.9 Environment and reproducibility

- **Versions**: requirements are floor-pinned (`torch ≥ 2.0`, `torchvision ≥ 0.15`,
  `ART ≥ 1.17`, `timm ≥ 0.9`, …). For the chapter, freeze and quote the exact versions from
  the environment that ran the sweeps (`pip freeze` on Stanage), not the floors.
- **The dev/production hardware split** (RTX 3060 local; Stanage A100 for sweeps) doesn't
  threaten validity because the reported outcomes are accuracies and ASR under identical code,
  seeds and software — **except runtime/throughput**, which is a declared metric: two honest
  sentences needed. (1) The ResNet sweeps predate explicit `--gres=gpu:a100` pinning, so
  identical hardware across models is assumed, not logged. (2) Within the 2-GPU C&W jobs,
  cuda:0 ran 12–15% slower than cuda:1, consistently across models — so it does not bias
  cross-model comparisons, but the 2-GPU speed-up is ~1.87×, not 2×.
- **Determinism, stated honestly**: master seed 42 everywhere; `torch.manual_seed` +
  `cuda.manual_seed_all`; subset seeds derived and recorded per run. **cuDNN determinism flags
  were not set** — bitwise reproducibility is not claimed; statistical reproducibility over the
  30-subset protocol is the guarantee, and every raw per-subset row carries its
  `subset_seed` and `executor_device`.
- **Effective-config rule**: the SLURM scripts are the record of what ran (batch 128
  everywhere; C&W 60/9). Early `config.yaml` values that differed have been reconciled, but the
  chapter must quote the effective values.
- **The class-manifest system is worth two sentences as reproducibility infrastructure**: EuroSAT
  class indices come from `ImageFolder` directory ordering, so a partially-copied dataset
  silently renumbers classes — a truncated Stanage copy (18,193/27,000 images) produced ~0%
  accuracy with ASR = 0.0 across a full C&W/JSMA sweep before this was caught. Every checkpoint
  now ships a `*.classes.json` sidecar and `verify_environment.py` refuses to run on a
  mismatched dataset. Invalidated runs were discarded and re-run; an honest sentence about this
  failure mode strengthens, not weakens, the chapter.

## 4.10 Limitations — the ones the design itself creates

Beyond your listed four (single dataset; white-box only; PGD-AT attack-specific; subsets not
the full test set — the compute reason is C&W at 0.3–0.75 img/s, which makes full-partition
repetition unaffordable):

- **Single fine-tuning run per architecture *and* single training run per defended
  checkpoint** — the planned 3-seed ResNet repetition was not run, so architecture and
  defended-vs-defended comparisons carry unmeasured training variance. Differences of a few pp
  between defended variants inherit this caveat.
- **Single-setting attack hyperparameters**: PGD-40 with 1 restart, no iteration/restart sweep
  (the diagnostics D3/D4 from the plan were not run as sweeps); reported robustness is
  therefore a lower bound on what a costlier PGD might find, mitigated by the C&W/PGD-16
  cross-check.
- **JSMA's random-target variance** (per-subset sd up to 11.4 pp on defended cells) makes it
  the least precise instrument in the suite — a design consequence of adopting ART's targeted
  implementation under an untargeted criterion.
- **No bitwise determinism** (4.9) — reproducibility claim is statistical, not bit-exact.
