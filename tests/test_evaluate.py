import numpy as np
import pytest

from hergbench.evaluate import choose_threshold, classification_metrics


def test_perfect_separation_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = classification_metrics(y, p, threshold=0.5)
    assert m["auroc"] == 1.0 and m["auprc"] == 1.0
    assert m["sensitivity"] == 1.0 and m["specificity"] == 1.0
    assert m["mcc"] == 1.0 and (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 2, 0, 0)


def test_threshold_changes_only_threshold_dependent_metrics():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    a = classification_metrics(y, p, 0.5)
    b = classification_metrics(y, p, 0.95)
    assert a["auroc"] == b["auroc"] and a["brier"] == b["brier"]
    assert b["sensitivity"] == 0.0 and b["specificity"] == 1.0


def test_choose_threshold_recovers_the_separating_cut():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = choose_threshold(y, p)
    assert 0.3 < t < 0.7
    assert classification_metrics(y, p, t)["balanced_accuracy"] == 1.0


def test_choose_threshold_handles_constant_predictions():
    assert choose_threshold(np.array([0, 1]), np.array([0.4, 0.4])) == 0.5


def test_choose_threshold_rejects_unknown_objective():
    with pytest.raises(ValueError):
        choose_threshold(np.array([0, 1]), np.array([0.2, 0.8]), objective="f3")


def test_brier_rewards_calibration_over_confidence():
    y = np.array([1, 1, 0, 0])
    confident_wrong = classification_metrics(y, np.array([0.6, 0.6, 0.6, 0.6]), 0.5)["brier"]
    calibrated = classification_metrics(y, np.array([0.9, 0.8, 0.2, 0.1]), 0.5)["brier"]
    assert calibrated < confident_wrong
