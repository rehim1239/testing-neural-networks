

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from art.attacks.evasion import FastGradientMethod
from art.estimators.classification import PyTorchClassifier


def build_art_classifier(
    model: nn.Module,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    input_shape: tuple[int, int, int],
    num_classes: int,
    device: str = "cpu",
) -> PyTorchClassifier:
   
    # ART preprocessing expects arrays shaped (C, 1, 1) for per-channel stats.
    C = input_shape[0]
    art_mean = np.array(mean, dtype=np.float32).reshape(C, 1, 1)
    art_std  = np.array(std,  dtype=np.float32).reshape(C, 1, 1)

    criterion = nn.CrossEntropyLoss()
    # Optimizer is required by ART but unused during inference/attack generation.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    classifier = PyTorchClassifier(
        model=model,
        loss=criterion,
        optimizer=optimizer,
        input_shape=input_shape,
        nb_classes=num_classes,
        clip_values=(0.0, 1.0),
        preprocessing=(art_mean, art_std),
        device_type=device,
    )
    return classifier


class FGSMAttack:
    

    def __init__(
        self,
        classifier: PyTorchClassifier,
        eps: float,
        batch_size: int = 128,
    ) -> None:
        self.eps = eps
        self._attack = FastGradientMethod(
            estimator=classifier,
            eps=eps,
            eps_step=eps,          # single step — FGSM by definition
            targeted=False,
            num_random_init=0,     # deterministic (no random start)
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
