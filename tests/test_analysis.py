"""Tests for the M3 analysis helpers."""

from __future__ import annotations

import numpy as np
import pytest

from hergbench.analysis import (DEFAULT_SIM_EDGES, assign_buckets, bucket_names, bucket_shares,
                                calibration_error, calibration_table, fit_platt,
                                match_distribution, matched_metric, metric_by_bucket,
                                unmatched_target_share)


def test_bucket_names_match_edges():
    assert bucket_names() == ["[0.0,0.3)", "[0.3,0.4)", "[0.4,0.5)", "[0.5,0.7)", "[0.7,1.0)"]
    assert len(bucket_names(DEFAULT_SIM_EDGES)) == len(DEFAULT_SIM_EDGES) - 1


def test_assign_buckets_edges_are_left_closed():
    sim = [0.0, 0.29, 0.3, 0.39, 0.4, 0.5, 0.69, 0.7, 1.0]
    assert list(assign_buckets(sim)) == [0, 0, 1, 1, 2, 3, 3, 4, 4]


def test_assign_buckets_flags_out_of_range():
    assert list(assign_buckets([-0.1, 1.5, 0.2])) == [-1, -1, 0]


def test_metric_by_bucket_keeps_small_buckets_as_nan():
    rng = np.random.default_rng(0)
    # bucket 0 gets 5 molecules (below min_n), bucket 4 gets 200
    sim = np.concatenate([np.full(5, 0.1), np.full(200, 0.8)])
    y = np.concatenate([[0, 1, 0, 1, 0], rng.integers(0, 2, 200)])
    p = rng.random(205)
    tab = metric_by_bucket(y, p, assign_buckets(sim), min_n=30)
    assert len(tab) == 5
    assert tab.loc[0, "n"] == 5 and np.isnan(tab.loc[0, "auroc"])
    assert tab.loc[0, "brier"] == pytest.approx(np.mean((p[:5] - y[:5]) ** 2))
    assert tab.loc[4, "n"] == 200 and not np.isnan(tab.loc[4, "auroc"])
    assert tab.loc[2, "n"] == 0 and np.isnan(tab.loc[2, "prevalence"])


def test_metric_by_bucket_recovers_a_planted_ordering():
    sim = np.full(100, 0.8)
    y = np.array([0] * 50 + [1] * 50)
    p = np.concatenate([np.linspace(0.0, 0.4, 50), np.linspace(0.6, 1.0, 50)])
    tab = metric_by_bucket(y, p, assign_buckets(sim))
    assert tab.loc[4, "auroc"] == pytest.approx(1.0)


def test_calibration_table_bins_partition_the_data():
    rng = np.random.default_rng(1)
    p = rng.random(500)
    y = rng.binomial(1, p)
    tab = calibration_table(y, p, n_bins=10)
    assert tab["n"].sum() == 500
    assert tab["lo"].iloc[0] == 0.0 and tab["hi"].iloc[-1] == 1.0


def test_calibration_error_zero_for_a_perfectly_calibrated_score():
    # p is the true probability, and each bin holds many samples, so observed ~= predicted
    rng = np.random.default_rng(2)
    p = rng.random(200_000)
    y = rng.binomial(1, p)
    err = calibration_error(y, p, n_bins=10)
    assert err["ece"] < 0.01
    assert err["mean_predicted"] == pytest.approx(err["observed_prevalence"], abs=0.01)


def test_calibration_error_detects_a_shifted_score():
    rng = np.random.default_rng(3)
    truth = rng.random(20_000)
    y = rng.binomial(1, truth)
    shifted = np.clip(truth + 0.2, 0, 1)
    assert calibration_error(y, shifted, n_bins=10)["ece"] > 0.1


def test_fit_platt_corrects_a_shift_and_leaves_ranking_intact():
    rng = np.random.default_rng(4)
    truth = rng.random(5000)
    y = rng.binomial(1, truth)
    shifted = np.clip(truth + 0.25, 1e-6, 1 - 1e-6)
    cal = fit_platt(y, shifted)          # fitted on this set, applied to a fresh one
    truth2 = rng.random(5000)
    y2 = rng.binomial(1, truth2)
    shifted2 = np.clip(truth2 + 0.25, 1e-6, 1 - 1e-6)
    before = calibration_error(y2, shifted2)["ece"]
    after = calibration_error(y2, cal(shifted2))["ece"]
    assert after < before / 2
    assert np.all(np.diff(cal(np.sort(shifted2))) >= -1e-9)   # monotone, so AUROC is unchanged


def test_fit_platt_is_identity_on_a_single_class():
    p = np.linspace(0.1, 0.9, 20)
    assert np.allclose(fit_platt(np.zeros(20, dtype=int), p)(p), p)


def test_match_distribution_matches_the_target_shares():
    rng = np.random.default_rng(5)
    source = np.array([0] * 400 + [4] * 400)
    target = np.array([0] * 100 + [4] * 300)      # target is 25% / 75%
    take = match_distribution(source, target, 5, rng)
    shares = bucket_shares(source[take], 5)["share"].to_numpy()
    assert shares[0] == pytest.approx(0.25, abs=0.01)
    assert shares[4] == pytest.approx(0.75, abs=0.01)
    assert len(np.unique(take)) == len(take)      # sampled without replacement
    assert set(take) <= set(range(len(source)))


def test_match_distribution_is_limited_by_the_scarcest_bucket():
    rng = np.random.default_rng(6)
    source = np.array([0] * 10 + [4] * 1000)
    target = np.array([0] * 500 + [4] * 500)      # needs half from bucket 0, only 10 available
    take = match_distribution(source, target, 5, rng)
    assert len(take) == pytest.approx(20, abs=1)


def test_match_distribution_renormalizes_over_buckets_the_source_can_supply():
    rng = np.random.default_rng(7)
    source = np.array([4] * 100)
    target = np.array([0] * 50 + [4] * 50)
    take = match_distribution(source, target, 5, rng)
    assert set(source[take]) == {4} and len(take) == 100
    # half the target distribution could not be matched, and the caller can see that
    assert unmatched_target_share(source, target, 5) == pytest.approx(0.5)
    assert unmatched_target_share(np.array([0, 4]), target, 5) == 0.0


def test_matched_metric_removes_a_similarity_driven_gap():
    """A model that is accurate on similar molecules and random on novel ones.

    The source set is similarity-rich (so it scores well) and the target is novelty-rich. After
    matching, the source's AUROC must fall towards the target's.
    """
    rng = np.random.default_rng(8)

    def make(n_novel, n_similar):
        y = rng.integers(0, 2, n_novel + n_similar)
        p = np.concatenate([rng.random(n_novel),                     # novel: pure noise
                            y[n_novel:] * 0.5 + rng.random(n_similar) * 0.4])
        b = np.array([0] * n_novel + [4] * n_similar)
        return y, p, b

    ys, ps, bs = make(100, 900)
    yt, pt, bt = make(600, 400)
    raw_source = metric_by_bucket(ys, ps, bs).loc[4, "auroc"]
    assert raw_source > 0.8
    from hergbench.evaluate import classification_metrics
    pooled_source = classification_metrics(ys, ps, 0.5)["auroc"]
    pooled_target = classification_metrics(yt, pt, 0.5)["auroc"]
    out = matched_metric(ys, ps, bs, bt, 5, n_draws=40, seed=0)
    assert pooled_source > out["auroc_matched"] > pooled_target - 0.08
    assert out["draws_used"] == 40 and out["matched_n"] > 100


def test_matched_metric_is_seed_reproducible():
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 600)
    p = rng.random(600)
    bs = np.array([0] * 200 + [4] * 400)
    bt = np.array([0] * 300 + [4] * 300)
    a = matched_metric(y, p, bs, bt, 5, n_draws=20, seed=11)
    b = matched_metric(y, p, bs, bt, 5, n_draws=20, seed=11)
    c = matched_metric(y, p, bs, bt, 5, n_draws=20, seed=12)
    assert a == b and a["auroc_matched"] != c["auroc_matched"]


def test_bucket_shares_sums_to_one():
    b = np.array([0, 0, 3, 4, 4, 4])
    tab = bucket_shares(b, 5)
    assert tab["share"].sum() == pytest.approx(1.0)
    assert tab.loc[4, "n"] == 3


def test_count_bucket_names_and_assignment():
    from hergbench.analysis import DEFAULT_DENSITY_EDGES, assign_count_buckets, count_bucket_names

    assert count_bucket_names() == ["0", "1-4", "5-24", ">=25"]
    assert count_bucket_names(DEFAULT_DENSITY_EDGES)[-1] == ">=25"
    counts = [0, 1, 4, 5, 24, 25, 10_000]
    assert list(assign_count_buckets(counts)) == [0, 1, 1, 2, 2, 3, 3]
    assert list(assign_count_buckets([-1])) == [-1]


def test_joint_cells_is_a_bijection_on_the_grid():
    from hergbench.analysis import joint_cells

    a = np.array([0, 0, 1, 2, 2])
    b = np.array([0, 3, 1, 0, 3])
    cells = joint_cells(a, b, 4)
    assert list(cells) == [0, 3, 5, 8, 11]
    assert list(cells // 4) == list(a) and list(cells % 4) == list(b)
    assert list(joint_cells([-1, 1], [2, -1], 4)) == [-1, -1]


def test_metric_by_bucket_accepts_explicit_labels():
    y = np.array([0, 1] * 60)
    p = np.concatenate([np.linspace(0, 1, 60), np.linspace(0, 1, 60)])
    buckets = np.array([0] * 60 + [1] * 60)
    tab = metric_by_bucket(y, p, buckets, min_n=10, labels=["0", "1-4"])
    assert list(tab["bucket_label"]) == ["0", "1-4"]
    assert tab["n"].sum() == 120


def test_matching_on_a_density_covariate_removes_a_density_driven_gap():
    """A model whose accuracy depends on neighbourhood density, not on max similarity.

    Every molecule sits in the same similarity bucket, so matching on similarity can do nothing,
    while matching on the density covariate must close the gap. This is the planted version of
    the M3b question.
    """
    from hergbench.analysis import joint_cells
    from hergbench.evaluate import classification_metrics

    rng = np.random.default_rng(21)

    def make(n_sparse, n_dense):
        y = rng.integers(0, 2, n_sparse + n_dense)
        p = np.concatenate([rng.random(n_sparse),                      # sparse: noise
                            y[n_sparse:] * 0.5 + rng.random(n_dense) * 0.4])
        sim_bucket = np.full(n_sparse + n_dense, 3)                    # identical similarity
        dens_bucket = np.array([0] * n_sparse + [3] * n_dense)
        return y, p, sim_bucket, dens_bucket

    ys, ps, sim_s, den_s = make(100, 900)        # random split: dense neighbourhoods
    yt, pt, sim_t, den_t = make(700, 300)        # group split: sparse neighbourhoods
    pooled_s = classification_metrics(ys, ps, 0.5)["auroc"]
    pooled_t = classification_metrics(yt, pt, 0.5)["auroc"]
    assert pooled_s - pooled_t > 0.1

    on_sim = matched_metric(ys, ps, sim_s, sim_t, 5, n_draws=40, seed=3)
    on_den = matched_metric(ys, ps, den_s, den_t, 4, n_draws=40, seed=3)
    on_joint = matched_metric(ys, ps, joint_cells(sim_s, den_s, 4),
                              joint_cells(sim_t, den_t, 4), 20, n_draws=40, seed=3)
    # similarity explains nothing here; density explains nearly all of it
    assert abs(on_sim["auroc_matched"] - pooled_s) < 0.02
    assert abs(on_den["auroc_matched"] - pooled_t) < 0.05
    assert abs(on_joint["auroc_matched"] - pooled_t) < 0.05
