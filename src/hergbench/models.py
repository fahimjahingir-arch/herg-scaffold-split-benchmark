"""Model zoo and hyperparameter selection.

Every model is a scikit-learn Pipeline so any preprocessing (scaling) is fitted inside the
training fold only. Hyperparameters are chosen on the *validation* partition of each split, never
on test, and the grids are deliberately small to stay CPU-feasible.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class PrevalenceBaseline(BaseEstimator, ClassifierMixin):
    """Predicts the training prevalence for every molecule: the floor any model must beat.

    Its AUROC is 0.5 by construction and its AUPRC equals the test prevalence, which makes it the
    reference point for reading every other number in the benchmark.
    """

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.prevalence_ = float(y.mean())
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.prevalence_)
        return np.column_stack([1 - p, p])


def model_space(seed: int) -> dict[str, dict]:
    """name -> {"build": callable(params) -> estimator, "grid": [params, ...], "features": key}."""
    return {
        "prevalence": {
            "features": "fp",
            "grid": [{}],
            "build": lambda p: PrevalenceBaseline(),
        },
        "logreg_fp": {
            "features": "fp",
            "grid": [{"C": c} for c in (0.1, 1.0, 10.0)],
            "build": lambda p: LogisticRegression(C=p["C"], max_iter=3000, solver="liblinear",
                                                  random_state=seed),
        },
        "rf_fp": {
            "features": "fp",
            "grid": [{"min_samples_leaf": m} for m in (1, 3)],
            "build": lambda p: RandomForestClassifier(
                n_estimators=300, min_samples_leaf=p["min_samples_leaf"], n_jobs=-1,
                random_state=seed),
        },
        "hgb_desc": {
            "features": "desc",
            "grid": [{"max_leaf_nodes": n, "learning_rate": lr}
                     for n, lr in ((31, 0.1), (15, 0.05))],
            "build": lambda p: Pipeline([
                ("scale", StandardScaler()),
                ("clf", HistGradientBoostingClassifier(
                    max_leaf_nodes=p["max_leaf_nodes"], learning_rate=p["learning_rate"],
                    max_iter=300, early_stopping=True, validation_fraction=0.15,
                    random_state=seed))]),
        },
        "logreg_desc": {
            "features": "desc",
            "grid": [{"C": c} for c in (0.1, 1.0)],
            "build": lambda p: Pipeline([
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(C=p["C"], max_iter=3000, random_state=seed))]),
        },
    }


@dataclass
class Fitted:
    name: str
    params: dict
    estimator: object
    threshold: float
    valid_score: float


def predict_scores(estimator, X) -> np.ndarray:
    return np.asarray(estimator.predict_proba(X))[:, 1]
