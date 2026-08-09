"""
utils/sanity.py
---------------
Pre-flight checks that abort a run before it burns GPU hours on a broken setup.

An adversarial sweep degrades silently: if the labels and the model's output
indices disagree, every attack still "runs", every CSV still gets written, and
the only sign of trouble is that clean accuracy is 0% and ASR is 0.0 (see
`attack_success_rate` in utils/metrics.py — with no correctly-classified clean
images, its denominator is zero). A multi-hour C&W run can complete perfectly
and produce nothing usable. These checks turn that into an exception in the
first few seconds instead.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


class SanityCheckError(RuntimeError):
    """Raised when a pre-flight check indicates the run would produce garbage."""


def load_finetune_record(
    model_name: str,
    repo_root: str | Path,
    results_dir: str | Path = "results",
    variant: str | None = None,
) -> dict | None:
    """
    Read the fine-tuning record for `model_name` — the recipe and clean
    accuracy finetune_eurosat.py (or, for a defence `variant`,
    defences/adversarial_training.py) saved alongside the checkpoint.

    The record must belong to the same variant as the checkpoint being
    evaluated: an adversarially trained model has deliberately lower clean
    accuracy, and comparing it against the *baseline* record would either trip
    the clean-accuracy gate spuriously or, worse, mask a real problem.

    Tries results/tables/finetune_<qualified>_eurosat.json first, then falls
    back to the checkpoint's class manifest (which also carries
    clean_accuracy). Returns None if neither exists.
    """
    repo_root = Path(repo_root)
    qualified = model_name if not variant else f"{model_name}_{variant}"

    record_path = repo_root / results_dir / "tables" / f"finetune_{qualified}_eurosat.json"
    if record_path.exists():
        with open(record_path) as f:
            return json.load(f)

    manifest_path = repo_root / "models" / "checkpoints" / f"{qualified}_eurosat.classes.json"
    if manifest_path.exists():
        with open(manifest_path) as f:
            return json.load(f)

    return None


def assert_clean_accuracy(
    measured: float,
    expected: float | None,
    tol: float = 0.10,
    context: str = "",
) -> None:
    """
    Abort if measured clean accuracy has fallen far below what fine-tuning
    recorded for this checkpoint.

    Args:
        measured: clean accuracy just measured on the evaluation subsets.
        expected: clean accuracy recorded at fine-tuning time. None (no record
                  available) downgrades this to a warning — the check can't run,
                  but that shouldn't block the sweep.
        tol:      how far below `expected` is tolerated. The gap this exists to
                  catch is ~95 points wide, so a loose tolerance is fine and
                  won't fire on ordinary run-to-run variation.
        context:  short description of where the check ran, for the message.
    """
    where = f" [{context}]" if context else ""

    if expected is None:
        log.warning(
            f"No fine-tuning record found{where} — cannot verify clean accuracy "
            f"(measured {measured*100:.2f}%). Run "
            f"experiments/phase1_whitebox/verify_environment.py to check this machine."
        )
        return

    if measured < expected - tol:
        raise SanityCheckError(
            f"Clean accuracy is {measured*100:.2f}%{where}, but this checkpoint scored "
            f"{expected*100:.2f}% at fine-tuning time. Refusing to run the attack sweep — "
            f"the results would be meaningless (with no correctly-classified clean images, "
            f"ASR is 0.0 by definition regardless of how well the attack works).\n\n"
            f"Most likely cause: the local EuroSAT copy has a different class ordering than the "
            f"one this model was fine-tuned against. Class indices come from ImageFolder's "
            f"directory order, so a missing or partial class directory renumbers every class "
            f"after it, and accuracy collapses to ~0% rather than to chance.\n\n"
            f"Diagnose with:\n"
            f"    python experiments/phase1_whitebox/verify_environment.py"
        )

    log.info(f"  Clean-accuracy check passed{where}: {measured*100:.2f}% vs {expected*100:.2f}% at fine-tuning")
