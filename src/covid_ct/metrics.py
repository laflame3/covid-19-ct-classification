"""Binary metrics with COVID fixed as the positive class."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from covid_ct import POSITIVE_CLASS


def binary_metrics(
    y_true: list[int], probabilities: list[float], threshold: float = 0.5
) -> dict[str, float | None]:
    truth = np.asarray(y_true, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if truth.shape != scores.shape or truth.ndim != 1 or truth.size == 0:
        raise ValueError("truth and probabilities must be non-empty one-dimensional arrays")
    if not np.isin(truth, [0, POSITIVE_CLASS]).all() or not ((0 <= scores) & (scores <= 1)).all():
        raise ValueError("labels must be binary and probabilities must be within [0, 1]")
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if tn + fp else 0.0
    result = {
        "precision_covid": precision_score(truth, predictions, zero_division=0),
        "sensitivity_covid": recall_score(truth, predictions, zero_division=0),
        "specificity": specificity,
        "f1_covid": f1_score(truth, predictions, zero_division=0),
        "pr_auc_covid": average_precision_score(truth, scores) if len(set(truth)) == 2 else None,
        "brier_score": brier_score_loss(truth, scores),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }
    if len(set(truth)) == 2:
        result["roc_auc_covid"] = roc_auc_score(truth, scores)
    else:
        result["roc_auc_covid"] = None
    return result
