"""Validation-only threshold selection and classification metrics."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


def choose_threshold(labels, probabilities) -> float:
    """Maximize validation F1 and break ties in favor of a higher cutoff."""
    scores = np.unique(probabilities)
    midpoints = (scores[:-1] + scores[1:]) / 2
    candidates = np.r_[0.0, midpoints, 1.0]
    return float(max(candidates, key=lambda cutoff: (
        f1_score(labels, probabilities > cutoff, zero_division=0), cutoff
    )))


def classification_metrics(
    labels, probabilities, threshold: float, *, allow_single_class: bool = False,
) -> dict[str, float | None]:
    predicted = probabilities > threshold
    ranking_defined = not allow_single_class or np.unique(labels).size == 2
    return {
        "average_precision": float(average_precision_score(labels, probabilities)) if ranking_defined else None,
        "roc_auc": float(roc_auc_score(labels, probabilities)) if ranking_defined else None,
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "churn_prevalence": float(np.mean(labels)),
    }


def matrix(labels, probabilities, threshold: float) -> list[list[int]]:
    return confusion_matrix(labels, probabilities > threshold, labels=[0, 1]).tolist()


def candidate_eligible(test: dict[str, float]) -> bool:
    return test["average_precision"] > test["churn_prevalence"] and test["roc_auc"] > 0.5
