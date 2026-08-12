

from __future__ import annotations

import numpy as np

from art.attacks.evasion import CarliniL2Method
from art.estimators.classification import PyTorchClassifier


class CWL2Attack:
    """
    Carlini & Wagner L2 attack (Carlini & Wagner 2017): an optimisation-based
    white-box adversary that searches directly for the minimum-L2 perturbation
    that flips the prediction, rather than stepping within a fixed eps-ball.

    Unlike FGSM/I-FGSM/PGD, C&W has no eps budget — `confidence` controls how
    far past the decision boundary the search pushes (higher confidence =
    larger, more transferable perturbations), and `binary_search_steps` tunes
    the trade-off constant between misclassification and perturbation size.
    """

    def __init__(
        self,
        classifier: PyTorchClassifier,
        eps: float | None = None,
        confidence: float = 0.0,
        max_iter: int = 100,
        learning_rate: float = 0.01,
        binary_search_steps: int = 9,
        initial_const: float = 0.01,
        batch_size: int = 32,
    ) -> None:
        # eps is accepted (and ignored) only so this attack can be constructed
        # uniformly alongside FGSM/I-FGSM/PGD by run_eurosat.py's shared sweep
        # loop — C&W has no eps budget to apply.
        self.confidence = confidence
        self.max_iter = max_iter
        self.learning_rate = learning_rate
        self._attack = CarliniL2Method(
            classifier=classifier,
            confidence=confidence,
            targeted=False,
            learning_rate=learning_rate,
            binary_search_steps=binary_search_steps,
            max_iter=max_iter,
            initial_const=initial_const,
            batch_size=batch_size,
            verbose=False,
        )

    def generate(self, x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """
        Generate adversarial examples.

        Args:
            x: float32 (N, C, H, W) in [0, 1].
            y: (N,) true labels. This attack is untargeted, so y is the class to
               move *away* from — see PGDAttack.generate for what omitting it
               costs. Note the side effect on mean_l2: with true labels an
               already-misclassified image is already a success, so C&W returns
               it near-unperturbed and contributes ~0 to the mean. Quote
               mean_l2 over successfully-attacked, originally-correct images.

        Returns:
            x_adv: float32 (N, C, H, W) in [0, 1], clipped to valid range.
        """
        return self._attack.generate(x=x, y=y)

    def predict(self, classifier: PyTorchClassifier, x: np.ndarray) -> np.ndarray:
        """
        Return class predictions (argmax over logits) for a batch.

        Args:
            classifier: ART classifier (same one used to build this attack).
            x:          float32 (N, C, H, W) in [0, 1].

        Returns:
            (N,) int array of predicted class indices.
        """
        logits = classifier.predict(x)  # (N, num_classes)
        return np.argmax(logits, axis=1)
