"""Classification, ranking (Precision@K), calibration (ECE), and CI gate metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)


def expected_calibration_error(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute top-label Expected Calibration Error (ECE) across probability bins."""
    if len(y_true) == 0:
        return 0.0
    confidences = np.max(y_proba, axis=1)
    pred_idx = np.argmax(y_proba, axis=1)
    preds = classes[pred_idx]
    correct = (preds == y_true).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def compute_intent_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    classes: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute accuracy, macro-F1, weighted-F1, and optional ECE."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    if y_proba is not None and classes is not None:
        metrics["ece"] = expected_calibration_error(y_true, y_proba, classes)
    return metrics


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int = 20) -> float:
    """Compute Precision@K when prioritizing top-K highest-risk items."""
    if len(y_true) == 0:
        return 0.0
    k_eff = min(k, len(y_true))
    order = np.argsort(-scores)[:k_eff]
    return float(np.mean(y_true[order]))


def compute_cannibalization_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    k: int = 20,
) -> dict[str, float]:
    """Compute binary F1, precision, recall, PR-AUC, and Precision@K."""
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        f"precision_at_{k}": precision_at_k(y_true, y_score, k=k),
    }
