"""Small CPU-only baseline model with a portable numeric checkpoint."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


def fit_model(features: np.ndarray, labels: np.ndarray, *, seed: int, max_iter: int):
    model = LogisticRegression(random_state=seed, max_iter=max_iter)
    return model.fit(features, labels)


def save_checkpoint(model: LogisticRegression, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        coefficients=model.coef_,
        intercept=model.intercept_,
        classes=model.classes_,
        format_version=np.array([1]),
    )


def predict_checkpoint(path: Path, features: np.ndarray) -> np.ndarray:
    with np.load(path, allow_pickle=False) as checkpoint:
        coefficients = checkpoint["coefficients"]
        intercept = checkpoint["intercept"]
        classes = checkpoint["classes"]
    if not np.array_equal(classes, [0, 1]):
        raise ValueError("checkpoint classes must be [0, 1]")
    logits = features @ coefficients[0] + intercept[0]
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))
