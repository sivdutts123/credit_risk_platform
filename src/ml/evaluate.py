"""Evaluation metrics and reports.

Provides functions to compute ROC-AUC and Precision-Recall AUC as well as
some threshold-based statistics if needed.
"""
from typing import Dict
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, precision_score, recall_score


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """Compute and return ROC-AUC and PR-AUC.

    Args:
        y_true: binary ground-truth labels
        y_score: predicted scores/probabilities for the positive class

    Returns:
        A dict with keys: 'roc_auc', 'pr_auc'
    """
    metrics = {}
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    except Exception:
        metrics["roc_auc"] = float("nan")

    try:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        metrics["pr_auc"] = float(auc(recall, precision))
    except Exception:
        metrics["pr_auc"] = float("nan")

    return metrics


def evaluate_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Return precision, recall at a specific threshold."""
    preds = (y_score >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
    }

