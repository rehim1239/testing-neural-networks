# Phase 1 — White-Box Evasion: FGSM and I-FGSM on EuroSAT (ResNet-18)

## 1. Experimental Setup

A ResNet-18 fine-tuned on EuroSAT (SGD, lr 0.01, cosine schedule, 15 epochs, seed 42; 21,600 train / 5,400 test) achieved **96.04% clean accuracy** on the full test partition. Attacks were implemented via the IBM Adversarial Robustness Toolbox: FGSM (Goodfellow et al., 2015) and I-FGSM/BIM (Kurakin et al., 2016) with 10 iterations and step size ε/10, no random start.

Following the repeated sub-sampling protocol (Experimental Design §4.1), each (attack, ε) cell was evaluated on **30 independent 1,000-image subsets** of the test partition with fixed derived seeds, reported as mean ± 95% CI. Perturbation budgets: ε ∈ {2, 4, 8, 16}/255 (L∞), reference point ε = 8/255. ASR is defined over initially correctly classified samples only (standard definition). Measured mean and max L∞ perturbations matched the nominal budget exactly at every ε, confirming correct budget enforcement.

## 2. Results

| Attack | ε | Adv. accuracy (mean ± std) | ASR (mean ± std) |
|---|---|---|---|
| — (clean) | 0 | 95.37% ± 0.47 | — |
| FGSM | 2/255 | 45.63% ± 1.59 | 55.78% ± 1.62 |
| FGSM | 4/255 | 35.65% ± 1.23 | 65.48% ± 1.26 |
| FGSM | 8/255 | 22.30% ± 1.40 | 78.29% ± 1.53 |
| FGSM | 16/255 | 16.57% ± 1.29 | 83.49% ± 1.40 |
| I-FGSM | 2/255 