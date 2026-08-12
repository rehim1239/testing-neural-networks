

from __future__ import annotations

import numpy as np

from art.attacks.evasion import BasicIterativeMethod
from art.estimators.classification import PyTorchClassifier


class IFGSMAttack:
    """
    Iterative FGSM (I-FGSM / BIM, Kurakin et al. 2016): repeated small FGSM
    steps clipped back into the eps-ball, with no random start — the
    deterministic iterative counterpart to single-step FGSM.
    """

    def __init__(
        self,
        classifier: PyTorchClassifier,
        eps: float,
        max_iter: int = 10,
        eps_step: float | None = None,
        batch_size: int = 128,
    ) -> None:
        self.eps = eps
        self.max_iter = max_iter
        # Default step size follows Kurakin et al.: eps / max_iter.
        self.eps_step = eps_step if eps_step is not None else eps / max_iter
        self._attack = BasicIterativeMethod(
            estimator=classifier,
            eps=eps,
            eps_step=self.eps_step,
            max_iter=max_iter,
            targeted=False,
            batch_size=batch_size,
        )

    def generate(self, x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        """
        Generate adversarial examples.

        Args:
            x: float32 (N, C, H, W) in [0, 1].
            y: (N,) true labels — see PGDAttack.generate for why omitting them
               silently inflates adv_acc on any model whose clean accuracy is
               well below 100%.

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
