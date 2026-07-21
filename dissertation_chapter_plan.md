# Dissertation Chapter Plan — Testing Neural Networks

Structure confirmed with Rob, following the Experimental project type (Lecture 1, slide 12):
**Introduction → Literature Review → Approach → Experiments → Results and Discussion → Conclusions**

**Scope (confirmed):** white-box evasion attacks only — depth over breadth. More attacks, multiple models, per-attack comparison across architectures, datasets, and ε budgets. Black-box and backdoor quadrants dropped entirely (Rob's rule: drop, don't leave thin).

Target: 15,000–20,000 words (plan below budgets ~17,000).

## Overview Table

| Chapter | Word budget | Core job | Hard boundary (do NOT include) |
|---|---|---|---|
| 1. Introduction | ~1,200 (7%) | Motivate the problem, state research questions and contributions | Math, related-work detail, any results |
| 2. Literature Review | ~3,500 (20%) | Survey testing-NN + white-box adversarial literature, establish the gap (EuroSAT) | Your own method, setup, or findings |
| 3. Approach | ~3,000 (18%) | Formally define the white-box attacks (and defence) you use, and why | Datasets, hyperparameters, hardware, results |
| 4. Experiments | ~3,000 (18%) | Experimental design: models, datasets, ε sweep, metrics, statistical protocol | Any numbers/findings, attack theory (done in Ch.3) |
| 5. Results and Discussion | ~4,500 (26%) | Present results per research question, interpret, compare, limitations | New methods or setup details |
| 6. Conclusions | ~1,200 (7%) | Answer RQs, summarise contributions, future work | Anything not already in the dissertation |

## Chapter 1 — Introduction (~1,200 words)

Rob's three required elements: (1) what neural networks are, (2) why testing them is necessary, (3) why adversarial attack testing is particularly important.

**Include:**
- NNs as dominant approach in safety/security-relevant domains; brief EuroSAT/satellite motivation (attacker incentives: fraud, surveillance)
- The core framing: adversarial attacks as a *software testing methodology* (anchor on Sun et al.), not a pure security-threat story
- Why white-box specifically: worst-case testing — a white-box attacker bounds what any weaker attacker can do, so white-box robustness is the strongest test criterion
- Research questions, e.g.: (RQ1) how does robustness degrade with ε across attacks of increasing strength; (RQ2) how does robustness vary across architectures; (RQ3) do CIFAR-10 conclusions transfer to EuroSAT; (RQ4, if kept) how much does adversarial training recover
- Contributions list and one-paragraph dissertation outline (section A–F structure already drafted)

**Boundary:** every claim gets one or two sentences, not a treatment. If you're writing an equation or citing more than ~8 papers, it belongs in Ch.2/3. No results, not even hints.

## Chapter 2 — Literature Review (~3,500 words)

**Include:**
- Background/preliminaries: NN mechanics — layers, gradients, backpropagation, with illustrations (Bishop). Gradients deserve real space now: every attack you use is gradient-based
- Testing of DNNs as a field (Sun et al.) — establishes your framing
- White-box evasion in depth: Szegedy (discovery) → FGSM (Goodfellow) → I-FGSM/BIM (Kurakin) → PGD (Madry) → C&W — present as an evolution of attack strength; add any further attacks you adopt (e.g. DeepFool, MI-FGSM, AutoAttack) into this lineage
- Defences briefly: adversarial training (Madry) as the matched white-box defence
- One short paragraph positioning black-box and backdoor attacks as out of scope and why (depth over breadth) — cite one survey, then move on
- The gap: adversarial robustness rarely evaluated on satellite imagery (EuroSAT); cross-paper comparison unreliable (motivates in-house CIFAR-10 baseline)

**Boundary:** describe, compare, and critique *others'* work only. Group papers by theme, not one-paragraph-per-paper. ~20 papers is enough (Rob's estimate) — the narrower scope means deeper coverage of fewer papers, not more papers. No description of what *you* will do beyond the gap statement.

## Chapter 3 — Approach (~3,000 words)

**Include:**
- White-box threat model: full knowledge of architecture and weights, L∞-bounded perturbation, untargeted evasion — state it once, precisely
- Attacks as a graded test suite ordered by strength: FGSM (one-step) → I-FGSM/BIM (iterative) → PGD (iterative + random start, the reference first-order attack) → C&W (optimisation-based, strongest). Frame the ordering itself as the experimental instrument: it lets you measure *how much* attack strength matters
- Formal definition with equations for each attack; make the relationships explicit (I-FGSM generalises FGSM; PGD = I-FGSM + random start + projection; C&W changes the objective entirely)
- If adding attacks, slot them into the same lineage (DeepFool: minimal perturbation; MI-FGSM: momentum; AutoAttack: parameter-free ensemble)
- Defence (deprioritised per Rob): adversarial training and why it's the matched white-box defence
- Justify the selection: coverage of one-step/iterative/optimisation-based families

**Boundary:** this chapter is domain- and dataset-agnostic. The moment you mention CIFAR-10, EuroSAT, ResNet, ε values, ART, or GPUs — stop, that's Ch.4. No experiment procedure, no results.

## Chapter 4 — Experiments (~3,000 words)

This is where the experimental design (the runbook) lives.

**Include:**
- Research questions operationalised: what is measured to answer each RQ
- Models: ResNet-18, VGG-16, MobileNet-V2 — pre-trained published checkpoints (huyvnphan CIFAR-10 hub), rationale: avoid training idiosyncrasies confounding attack measurements. Architecture diversity (residual / plain deep / lightweight) is now a core experimental variable, not background — say why these three span the design space
- Datasets: CIFAR-10 (in-house control baseline) + EuroSAT (primary domain); shared fine-tuning recipe across all backbones (same optimiser, LR schedule, augmentation, epochs) so architecture is the only varying factor
- Attack configuration: ε ∈ {2, 4, 8, 16}/255 with ε = 8/255 as reference; per-attack parameters (PGD 40 iters, I-FGSM 10 iters, C&W confidence/iterations); note C&W is unbounded-ε (report perturbation size instead)
- Metrics: clean accuracy, robust accuracy vs ε, attack success rate; per-attack runtime cost (relevant to the testing-methodology framing: stronger tests cost more)
- Statistical protocol: repeated sub-sampling — 30 independent subsets of 1,000 images per (attack, ε, model, dataset) cell, seeds derived from master seed and reused across cells; report means with confidence intervals. This is what "testing more deeply" buys you — give it its own subsection
- Procedure: Phase 0 pilot (laptop) → white-box sweeps (Stanage) → consolidation
- Implementation: PyTorch + IBM ART; RTX 3060 pilot, Stanage A100/H100 via SLURM
- Reproducibility: central config.yaml, versions, checkpoint sources

**Boundary:** a reader should be able to *replicate* everything, but learn *nothing* about outcomes. No result numbers, no "we found that...". Don't re-derive attack math — cite Ch.3.

## Chapter 5 — Results and Discussion (~4,500 words)

**Include:**
- Structure by research question, not by chronological run order
- Baseline clean accuracies first (both datasets, all models)
- RQ1: robust accuracy vs ε curves per attack — does the theoretical strength ordering (FGSM < I-FGSM < PGD < C&W) hold empirically, and where do attacks diverge
- RQ2: architecture comparison — same attack, same ε, three models; which architectural traits correlate with robustness
- RQ3: CIFAR-10 vs EuroSAT — do rankings and degradation patterns transfer across domains
- RQ4 (if defence kept): adversarial training's recovery, and its clean-accuracy cost
- Use the statistical protocol: confidence intervals on every reported mean; only claim differences the intervals support
- Discussion: interpret *why* (link to attack mechanics from Ch.3), compare with published findings from Ch.2, note where EuroSAT behaves differently
- Threats to validity: single checkpoints per architecture, ε grid resolution, L∞ only, compute limits

**Boundary:** every result must trace to a setup described in Ch.4 — if you need to explain new setup here, move it back to Ch.4. Don't introduce new attacks. Bulk tables go in an appendix; main text carries only figures that answer RQs.

## Chapter 6 — Conclusions (~1,200 words)

**Include:**
- Direct answers to each research question, one paragraph each
- Contributions restated concretely (e.g. systematic white-box robustness evaluation on EuroSAT across three architectures and four+ attacks with a statistically grounded protocol)
- Honest limitations summary (brief — details were in Ch.5)
- Future work: the dropped quadrants are now your natural future-work section — black-box attacks (query-limited realism), backdoor/poisoning, other norms (L2), other remote-sensing datasets

**Boundary:** zero new information, citations, or results. If it wasn't said earlier, it can't appear here. Keep it tight — examiners read this right before marking.

## Scope rules (from Rob)

- White-box only, confirmed — black-box and backdoor chapters dropped entirely, not left thin
- Defences deprioritised relative to attacks if time runs short (adversarial training is the only defence in scope)
- Chapter-by-chapter feedback loop: send each chapter as it's drafted
