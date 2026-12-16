"""M7 benchmark machinery: blocks, matched cohorts, controls, paired inference, verdicts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hergbench import benchmark as B


def frame(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "mol_id": [f"M{i:03d}" for i in range(n)],
        "group": [f"G{i // 3:03d}" for i in range(n)],
        "group_s0": ["train"] * (n - 20) + ["valid"] * 10 + ["test"] * 10,
        "label": rng.integers(0, 2, n),
        "n_heavy": rng.integers(10, 40, n),
        "charge": 0,
        "desc_a": rng.normal(size=n), "desc_b": rng.normal(size=n),
        "extra_a": rng.normal(size=n), "extra_b": rng.normal(size=n),
        "qm_gap_ev_mean": rng.normal(size=n), "qm_dipole_debye_mean": rng.normal(size=n),
        "qm_n_heavy_atoms": rng.integers(10, 40, n).astype(float),
        "qm_n_conformers_used": 3.0,
    })


class TestBlocks:
    def test_qm_columns_exclude_bookkeeping(self):
        cols = B.qm_columns(frame())
        assert "qm_gap_ev_mean" in cols
        assert "qm_n_heavy_atoms" not in cols and "qm_n_conformers_used" not in cols

    def test_controls_available_when_asked(self):
        assert "qm_n_heavy_atoms" in B.qm_columns(frame(), include_controls=True)

    def test_classical_block_contains_no_qm_column(self):
        blocks = B.build_blocks(["desc_a", "desc_b"], ["qm_gap_ev_mean"], ["extra_a"],
                                list(B.QM_CONTROL_COLUMNS))
        base = next(b for b in blocks if b.name == "classical")
        assert not any(c.startswith(B.QM_PREFIX) for c in base.columns)

    def test_dimension_control_matches_the_qm_block_size(self):
        qm = ["qm_gap_ev_mean", "qm_dipole_debye_mean"]
        blocks = B.build_blocks(["desc_a", "desc_b"], qm, ["extra_a", "extra_b"],
                                list(B.QM_CONTROL_COLUMNS))
        by = {b.name: b for b in blocks}
        assert by["classical+extra"].n_features == by["classical+qm"].n_features

    def test_every_block_is_a_superset_of_nothing_unexpected(self):
        blocks = B.build_blocks(["desc_a"], ["qm_gap_ev_mean"], ["extra_a"],
                                list(B.QM_CONTROL_COLUMNS))
        assert {b.name for b in blocks} == {"classical", "classical+qm", "classical+extra",
                                            "classical+size", "qm_only"}


class TestMatchedCohort:
    def test_drops_only_incomplete_rows_and_reports_them(self):
        df = frame()
        df.loc[0, "qm_gap_ev_mean"] = np.nan
        cohort, audit = B.matched_cohort(df, ["qm_gap_ev_mean", "qm_dipole_debye_mean"])
        assert len(cohort) == len(df) - 1
        assert audit["n_dropped"] == 1 and audit["dropped_mol_ids"] == ["M000"]

    def test_complete_data_drops_nothing(self):
        df = frame()
        cohort, audit = B.matched_cohort(df, ["qm_gap_ev_mean"])
        assert len(cohort) == len(df) and audit["n_dropped"] == 0

    def test_coverage_by_stratum_reports_label_without_acting_on_it(self):
        df = frame()
        df.loc[df["label"] == 1, "qm_gap_ev_mean"] = np.nan
        cov = B.coverage_by_stratum(df, ["qm_gap_ev_mean"])
        by_label = cov[cov["stratum"] == "label"].set_index("value")["coverage"]
        assert by_label["1"] == 0.0 and by_label["0"] == 1.0


class TestNegativeControl:
    def test_shuffle_touches_training_rows_only(self):
        df = frame(seed=1)
        out = B.shuffle_within_train(df, ["qm_gap_ev_mean"], part_col="group_s0", seed=3)
        test_mask = df["group_s0"] == "test"
        assert (out.loc[test_mask, "qm_gap_ev_mean"].to_numpy()
                == df.loc[test_mask, "qm_gap_ev_mean"].to_numpy()).all()

    def test_shuffle_is_a_permutation_not_noise(self):
        df = frame(seed=1)
        out = B.shuffle_within_train(df, ["qm_gap_ev_mean"], part_col="group_s0", seed=3)
        tr = df["group_s0"] == "train"
        assert sorted(out.loc[tr, "qm_gap_ev_mean"].round(9)) == sorted(
            df.loc[tr, "qm_gap_ev_mean"].round(9))

    def test_shuffle_actually_changes_the_training_order(self):
        df = frame(seed=1)
        out = B.shuffle_within_train(df, ["qm_gap_ev_mean"], part_col="group_s0", seed=3)
        tr = df["group_s0"] == "train"
        assert not np.allclose(out.loc[tr, "qm_gap_ev_mean"], df.loc[tr, "qm_gap_ev_mean"])

    def test_other_columns_are_untouched(self):
        df = frame(seed=1)
        out = B.shuffle_within_train(df, ["qm_gap_ev_mean"], part_col="group_s0", seed=3)
        assert np.allclose(out["desc_a"], df["desc_a"])


class TestMetrics:
    def test_perfect_separation(self):
        m = B.metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        assert m["auroc"] == 1.0 and m["prevalence"] == 0.5

    def test_single_class_gives_nan_not_an_error(self):
        m = B.metrics([1, 1, 1], [0.2, 0.5, 0.9])
        assert np.isnan(m["auroc"]) and np.isnan(m["auprc"])
        assert not np.isnan(m["brier"])


class TestPairedBootstrap:
    def setup_method(self):
        rng = np.random.default_rng(0)
        self.y = np.r_[np.zeros(60), np.ones(60)].astype(int)
        self.groups = np.repeat([f"G{i}" for i in range(24)], 5)
        self.good = np.where(self.y == 1, rng.uniform(0.5, 1.0, 120),
                             rng.uniform(0.0, 0.5, 120))
        self.noise = rng.uniform(size=120)

    def test_model_against_itself_is_exactly_zero(self):
        r = B.paired_group_bootstrap(self.y, self.good, self.good, self.groups, n_boot=200)
        assert r["observed_delta"] == 0.0
        assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0

    def test_better_model_gets_a_positive_interval(self):
        r = B.paired_group_bootstrap(self.y, self.good, self.noise, self.groups, n_boot=400)
        assert r["observed_delta"] > 0.2 and r["ci_low"] > 0

    def test_groups_not_rows_are_resampled(self):
        r = B.paired_group_bootstrap(self.y, self.good, self.noise, self.groups, n_boot=100)
        assert r["n_groups"] == 24

    def test_single_class_resamples_are_discarded_not_counted_as_zero(self):
        y = np.r_[np.zeros(10), np.ones(2)].astype(int)
        groups = np.array(["A"] * 10 + ["B"] * 2)
        scores = np.linspace(0, 1, 12)
        r = B.paired_group_bootstrap(y, scores, scores[::-1], groups, n_boot=200)
        assert r["n_discarded"] > 0 and r["n_boot"] + r["n_discarded"] == 200


class TestVerdict:
    def test_clear_improvement(self):
        assert B.verdict(0.05, 0.03, 0.07) == "meaningful improvement"

    def test_clear_degradation(self):
        assert B.verdict(-0.05, -0.08, -0.03) == "meaningful degradation"

    def test_tight_null_is_called_a_null(self):
        assert B.verdict(0.004, -0.01, 0.012) == "no practically meaningful difference"

    def test_a_wide_interval_is_inconclusive_not_a_null(self):
        # The point of the protocol's threshold: 0.004 with a +/-0.06 interval says nothing.
        assert B.verdict(0.004, -0.06, 0.06) == "inconclusive at this sample size"

    def test_a_large_point_estimate_with_a_spanning_interval_is_inconclusive(self):
        assert B.verdict(0.03, -0.01, 0.07) == "inconclusive at this sample size"

    def test_threshold_matches_the_frozen_protocol(self):
        assert B.MEANINGFUL_DELTA == 0.02
