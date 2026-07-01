"""Evaluation boundary for binary COVID-positive research semantics."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from covid_ct.metrics import binary_metrics
from covid_ct.model import predict_checkpoint


def evaluate_checkpoint(
    checkpoint: Path, features: np.ndarray, labels: np.ndarray
) -> dict[str, float | None]:
    return binary_metrics(labels.tolist(), predict_checkpoint(checkpoint, features).tolist())
