"""Sigmoid (Platt) calibration wrapper with an externally fitted mapping.

Used when calibration parameters are fitted on out-of-fold predictions
(cross-validation) and then applied to a model trained on all folds.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-6


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class SigmoidCalibrated:
    """predict_proba = sigmoid(a * logit(base_prob) + b)."""

    def __init__(self, base, a: float, b: float) -> None:
        self.base = base
        self.a = float(a)
        self.b = float(b)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        raw = self.base.predict_proba(x)[:, 1]
        p = 1.0 / (1.0 + np.exp(-(self.a * logit(raw) + self.b)))
        return np.column_stack([1 - p, p])
