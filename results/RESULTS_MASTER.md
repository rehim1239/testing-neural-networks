# EuroSAT adversarial-attack results — master table

Every number is the mean over independent 1,000-image subsets drawn from the 5,400-image
held-out test partition, master seed 42, identical subsets across every cell.

**ASR** is attack success rate, conditioned on images the model classifies *correctly* on clean
input. An ASR of 100% means every originally-correct image was flipped. C&W and JSMA carry no ε
budget: C&W is an unbounded L2 minimum-norm attack, JSMA an L0 attack budgeted by γ=0.1.

Columns are the nine cells: three backbones × {undefended baseline, AT-PGD, AT-FGSM}.

| Attack / ε | R18 base | R18 AT-PGD | R18 AT-FGSM | VGG base | VGG AT-PGD | VGG AT-FGSM | MNv2 base | MNv2 AT-PGD | MNv2 AT-FGSM |
|---|---|---|---|---|---|---|---|---|---|
| FGSM 2/255 | 55.91 | 12.04 | 18.63 | 77.27 | 9.66 | 12.65 | 73.35 | 11.28 | 12.68 |
| FGSM 4/255 | 65.44 | 23.81 | 28.51 | 82.38 | 19.49 | 23.70 | 79.91 | 23.47 | 24.40 |
| FGSM 8/255 | 78.19 | 44.26 | 44.18 | 84.68 | 38.73 | 44.22 | 86.00 | 48.44 | 46.25 |
| FGSM 16/255 | 83.53 | 66.62 | 66.11 | 88.17 | 65.66 | 69.05 | 87.99 | 75.61 | 72.44 |
| I-FGSM 2/255 | 94.71 | 13.44 | 28.63 | 97.82 | 10.05 | 14.66 | 94.23 | 11.70 | 13.40 |
| I-FGSM 4/255 | 99.21 | 29.78 | 47.98 | 99.84 | 23.24 | 30.06 | 95.64 | 26.68 | 29.08 |
| I-FGSM 8/255 | 99.92 | 59.66 | 72.84 | 100.00 | 53.57 | 59.51 | 100.00 | 60.17 | 59.51 |
| I-FGSM 16/255 | 99.99 | 85.14 | 94.13 | 100.00 | 92.14 | 88.17 | 100.00 | 90.48 | 86.41 |
| PGD 2/255 | 99.38 | 14.32 | 32.10 | 99.54 | 10.28 | 14.78 | 99.87 | 12.29 | 14.47 |
| PGD 4/255 | 99.99 | 35.11 | 62.27 | 100.00 | 25.40 | 33.96 | 100.00 | 29.73 | 34.82 |
| PGD 8/255 | 100.00 | 72.00 | 90.64 | 100.00 | 66.19 | 71.34 | 100.00 | 72.70 | 70.67 |
| PGD 16/255 | 100.00 | 93.85 | 98.03 | 100.00 | 95.22 | 93.79 | 100.00 | 94.56 | 93.25 |
| **C&W** | 97.99 | 53.40 | 69.27 | 98.98 | 80.39 | 74.13 | 95.67 | 46.91 | 42.35 |
| **JSMA** | 97.30 | 61.28 | 62.50 | 95.42 | 83.72 | 78.80 | 87.82 | 68.77 | 63.58 |

*ASR %, higher = attack more effective.*

## Clean and adversarial accuracy

Clean accuracy is on the unperturbed test subsets. Robust accuracy is the accuracy that survives
PGD-40 at 8/255 — the reference budget — over the whole subset, not just originally-correct images.

| Model | Variant | Clean acc % | Robust acc % (PGD 8/255) | Clean cost vs baseline |
|---|---|---|---|---|
| ResNet-18 | Baseline | 95.38 | 0.00 | — |
| ResNet-18 | AT-PGD | 70.54 | 19.76 | −24.84 pp |
| ResNet-18 | AT-FGSM | 78.75 | 7.37 | −16.63 pp |
| VGG-16-BN | Baseline | 98.26 | 0.00 | — |
| VGG-16-BN | AT-PGD | 84.09 | 28.44 | −14.16 pp |
| VGG-16-BN | AT-FGSM | 82.91 | 23.76 | −15.35 pp |
| MobileNetV2 | Baseline | 96.97 | 0.00 | — |
| MobileNetV2 | AT-PGD | 75.83 | 20.70 | −21.14 pp |
| MobileNetV2 | AT-FGSM | 75.99 | 22.29 | −20.98 pp |

## The C&W anomaly

An unbounded minimum-norm attack cannot rationally succeed *less* often than an ε-bounded one:
PGD at 16/255 is a strictly smaller search space than C&W with no budget at all. Where the gap
below is negative, C&W is under-performing an attack it should dominate.

| Model | Variant | C&W ASR % | PGD 16/255 ASR % | Gap (pp) |
|---|---|---|---|---|
| ResNet-18 | Baseline | 97.99 | 100.00 | **-2.01** |
| ResNet-18 | AT-PGD | 53.40 | 93.85 | **-40.44** |
| ResNet-18 | AT-FGSM | 69.27 | 98.03 | **-28.76** |
| VGG-16-BN | Baseline | 98.98 | 100.00 | **-1.02** |
| VGG-16-BN | AT-PGD | 80.39 | 95.22 | **-14.83** |
| VGG-16-BN | AT-FGSM | 74.13 | 93.79 | **-19.66** |
| MobileNetV2 | Baseline | 95.67 | 100.00 | **-4.33** |
| MobileNetV2 | AT-PGD | 46.91 | 94.56 | **-47.66** |
| MobileNetV2 | AT-FGSM | 42.35 | 93.25 | **-50.90** |

Baselines fall in [-4.33, -1.02] pp; defended cells in [-50.90, -14.83] pp. The two ranges do not overlap.

The gap is **not** a C&W budget artefact. Three cells were re-run at `max_iter=200` (3.33× the
budget, 3.1–3.4× the wall-clock): ASR moved by at most +0.30 pp, and on `mobilenet_v2_at_fgsm_eps4`
every metric agreed to 1.6e-06 — float32 epsilon. C&W is converged at `max_iter=60`.

## Reading notes

- **Repeats.** n=30 subsets in every cell and for every attack. The earlier n=10 / n=30
  asymmetry on C&W and JSMA against the defended checkpoints is gone; no sample-size caveat
  is needed. One contrast remains inconclusive: MobileNetV2 JSMA AT-FGSM vs AT-PGD is
  −5.19 pp, 95% CI [−11.12, +0.73], p=0.084, d_z=−0.33 — small and bounded, but the interval
  still crosses zero. At this effect size n=76 would be needed for 80% power (n=30 gives 41%).
  Report it as a small difference that could not be resolved, not as no difference.
- **JSMA variance.** JSMA ASR against hardened checkpoints varies far more between subsets than
  C&W does — subset-level sd of 6.9–11.4 pp against C&W's 1.2–1.9 pp on the same cells. This is why the
  defended JSMA confidence intervals are wide even at n=30, and why the n=10 estimates were
  unstable: `mobilenet_v2_at_fgsm_eps4` moved 55.91 → 63.58 pp when the sample tripled. Quote
  the interval, not the point estimate, for any defended JSMA number.
- **Training budget.** AT-PGD is PGD-7 at ε=4/255, step 1/255, random start. AT-FGSM is single-step
  FGSM at ε=4/255. The *evaluation* grid spans 2–16/255, so robustness is reported both inside and
  outside the training budget — the two uses of "4/255" and "8/255" are different quantities.
- **adv_acc.** Corrected to `clean_acc × (1 − ASR)` on the nine JSMA cells that were measured before
  ART received true labels. ASR is unaffected by that correction, by construction.
- **Perturbation sizes** (mean L2 / L∞) are deliberately absent. For C&W and JSMA they were optimised
  against the wrong reference class on originally-misclassified images and are not correctable from
  the stored tables; they need re-running before being quoted.

Per-cell tables with 95% confidence intervals and repeat counts: `RESULTS_DETAIL.md`.
Regenerate both files with `python experiments/phase4_consolidation/make_results_tables.py`.
