import numpy as np
import pytest

from hergbench.models import PrevalenceBaseline, model_space, predict_scores


def test_prevalence_baseline_is_constant_and_calibrated():
    y = np.array([1, 1, 1, 0])
    m = PrevalenceBaseline().fit(np.zeros((4, 3)), y)
    p = predict_scores(m, np.zeros((10, 3)))
    assert p.shape == (10,)
    assert np.allclose(p, 0.75)


def test_prevalence_baseline_auroc_is_chance():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    m = PrevalenceBaseline().fit(np.zeros((200, 2)), y)
    assert roc_auc_score(y, predict_scores(m, np.zeros((200, 2)))) == 0.5


@pytest.mark.parametrize("name", ["logreg_fp", "rf_fp", "hgb_desc", "logreg_desc", "prevalence"])
def test_every_model_fits_and_scores_in_unit_interval(name):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 8))
    y = (X[:, 0] + rng.normal(scale=0.3, size=120) > 0).astype(int)
    spec = model_space(seed=0)[name]
    est = spec["build"](spec["grid"][0]).fit(X, y)
    p = predict_scores(est, X)
    assert p.shape == (120,) and ((p >= 0) & (p <= 1)).all()


def test_model_space_is_seeded_reproducibly():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 6))
    y = (X[:, 1] > 0).astype(int)
    spec = model_space(seed=7)["rf_fp"]
    a = predict_scores(spec["build"](spec["grid"][0]).fit(X, y), X)
    b = predict_scores(model_space(seed=7)["rf_fp"]["build"](spec["grid"][0]).fit(X, y), X)
    np.testing.assert_allclose(a, b)


def test_grids_are_non_empty_and_feature_keys_known():
    for name, spec in model_space(0).items():
        assert spec["grid"], name
        assert spec["features"] in {"fp", "desc"}, name
