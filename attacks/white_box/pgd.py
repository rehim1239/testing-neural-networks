

from __future__ import annotations

import numpy as np

from art.attacks.evasion import ProjectedGradientDescent
from art.estimators.classification import PyTorchClassifier


class PGDAttack:
    """
    Projected Gradient Descent (Madry et al. 2018): iterative FGSM with a
    random start inside the eps-ball at every restart — the standard strong
    first-order white-box adversary, and I-FGSM's random-start counterpart.
    """

    def __init__(
        self,
        classifier: PyTorchClassifier,
        eps: float,
        max_iter: int = 40,
        eps_step: float | None = None,
        num_random_init: int = 1,
        batch_size: int = 64,
    ) -> None:
        self.eps = eps
        self.max_iter = max_iter
        # Default step size follows Madry et al.: eps / 4.
        self.eps_step = eps_step if eps_step is not None else eps / 4
        self.num_random_init = num_random_init
        self._attack = ProjectedGradientDescent(
            estimator=classifier,
            eps=eps,
            eps_step=self.eps_step,
            max_iter=max_iter,
            targeted=False,
            num_random_init=num_random_init,
            batch_size=batch_size,
        )

    def generate(self, x: np.ndarray) -> np.ndarray:
        """
        Generate adversarial examples.

        Args:
            x: float32 (N, C, H, W) in [0, 1].

        Returns:
            x_adv: float32 (N, C, H, W) in [0, 1], clipped to valid range.
        """
        return self._attack.generate(x=x)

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
