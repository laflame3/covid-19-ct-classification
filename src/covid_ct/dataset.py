"""Deterministic non-medical tabular data for exercising the pipeline only."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def synthetic_dataset(
    *, seed: int, n_samples: int, n_features: int, test_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return a stratified synthetic split; labels use COVID=1 semantics only by convention."""
    if n_samples < 40 or n_features < 2 or not 0 < test_fraction < 1:
        raise ValueError("invalid synthetic dataset configuration")
    features, labels = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 2),
        n_redundant=0,
        class_sep=1.2,
        random_state=seed,
    )
    return train_test_split(
        features, labels.astype(int), test_size=test_fraction, stratify=labels, random_state=seed
    )
