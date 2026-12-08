"""Threshold selection and classification metrics.

Thresholds come from the validation partition only. Reporting a threshold-dependent metric
(sensitivity, specificity) at a cut-off tuned on the test set is a common way to inflate a
benchmark, so the two steps are kept in separate functions with separate inputs.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             matthews_corrcoef, roc_auc_score)


def choose_threshold(y_valid, p_valid, objective: str = "balanced_accuracy") -> float:
    """Pick the probability cut-off maximizing ``objective`` on the validation set.

    Candidate cut-offs are the midpoints between consecutive unique predicted probabilities, so
    the search is exhaustive over distinct classifications rather than an arbitrary grid.
    """
    y = np.asarray(y_valid)
    p = np.asarray(p_valid, dtype=float)
    uniq = np.unique(p)
    if len(uniq) < 2:
        return 0.5
    cuts = (uniq[:-1] + uniq[1:]) / 2
    if objective == "balanced_accuracy":
        score = lambda t: balanced_accuracy_score(y, p >= t)
    elif objective == "mcc":
        score = lambda t: matthews_corrcoef(y, p >= t)
    else:
        raise ValueError(f"unknown objective {objective!r}")
    scores = np.array([score(t) for t in cuts])
    return float(cuts[scores.argmax()])


def classification_metrics(y_true, p_pred, threshold: float) -> dict:
    """Threshold-free (AUROC/AUPRC/Brier) and threshold-dependent metrics in one dict."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p_pred, dtype=float)
    yhat = (p >= threshold).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "prevalence": float(y.mean()),
        "threshold": float(threshold),
        "auroc": float(roc_auc_score(y, p)) if both else float("nan"),
        "auprc": float(average_precision_score(y, p)) if both else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y, yhat)) if both else float("nan"),
        "mcc": float(matthews_corrcoef(y, yhat)) if both else float("nan"),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }
