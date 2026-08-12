

from __future__ import annotations

import numpy as np

from art.attacks.evasion import SaliencyMapMethod
from art.estimators.classification import PyTorchClassifier
from art.utils import random_targets


class JSMAAttack:
    """
    Jacobian-based Saliency Map Attack (Papernot et al. 2016): an L0-style
    white-box adversary that greedily perturbs the individual pixels a
    saliency map ranks as most influential toward a target class, instead
    of taking a gradient step over the whole image like FGSM/I-FGSM/PGD.

    Like C&W, JSMA has no eps budget — `theta` sets how much each perturbed
    pixel is pushed per step, and `gamma` caps the maximum fraction of
    pixels the attack is allowed to touch. ART's implementation is
    internally targeted; passing no target labels to `generate()` makes it
    pick a random incorrect class per image (art.utils.random_targets),
    giving an untargeted-equivalent attack that matches the interface used
    by FGSM/I-FGSM/PGD/C&W elsewhere in this codebase.

    JSMA recomputes a full Jacobian over all classes and re-evaluates the
    remaining search space every iteration, so it scales far worse with
    image size than FGSM/PGD/C&W — expect it to be the slowest attack in
    this codebase on EuroSAT's 64x64 images (12,288 features, vs. the 784
    of the MNIST images JSMA was originally benchmarked on).
    """

    def __init__(
        self,
        classifier: PyTorchClassifier,
        eps: float | None = None,
        theta: float = 0.1,
        gamma: float = 1.0,
        batch_size: int = 32,
    ) -> None:
        # eps is accepted (and ignored) only so this attack can be constructed
        # uniformly alongside FGSM/I-FGSM/PGD by run_eurosat.py's shared sweep
        # loop — JSMA has no eps budget to apply.
        self.theta = theta
        self.gamma = gamma
        self._attack = SaliencyMapMethod(
            classifier=classifier,
            theta=theta,
            gamma=gamma,
            batch_size=batch_size,
            verbose=False,
        )

    def generate(self, x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """
        Generate adversarial examples.

        Args:
            x: float32 (N, C, H, W) in [0, 1].
            y: (N,) true labels. Unlike the untargeted attacks, these are not
               handed to ART as-is — this attack is internally targeted, so
               they are used to draw a random target class that differs from
               the *true* label.

        Returns:
            x_adv: float32 (N, C, H, W) in [0, 1], clipped to valid range.
        """
        # Left to itself ART draws the random target from
        # `estimator.predict(x)`, i.e. a class differing from the model's
        # PREDICTION. On an already-misclassified image the true class is then
        # a legal target, so the attack can drive the image onto the correct
        # label and it scores as robust. Drawing from the true label instead
        # keeps the target wrong by construction, which is what the
        # untargeted-equivalent framing in the class docstring assumes.
        if y is None:
            return self._attack.generate(x=x)
        return self._attack.generate(x=x, y=random_targets(y, self._attack.estimator.nb_classes))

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
