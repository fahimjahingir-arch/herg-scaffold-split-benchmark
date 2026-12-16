"""Cohort selection and the repeat-determinism comparison, without running any chemistry."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hergbench import pilot as P


def splits_frame(n: int = 120) -> pd.DataFrame:
    """A synthetic split manifest: real SMILES of varying size, with labels present."""
    cores = ["C", "CC", "CCC", "CCCC", "CCCCC", "CCCCCC", "c1ccccc1", "c1ccccc1C",
             "c1ccccc1CC", "CCO", "CCCO", "CC(=O)O", "c1ccncc1", "C1CCCCC1", "CC(C)CC(C)C"]
    rows = []
    for i in range(n):
        smi = cores[i % len(cores)] + "O" * (i % 3)
        rows.append({"mol_id": f"M{i:05d}", "smiles": smi,
                     "label": i % 2,  # present, and never read by the cohort rule
                     "group_s0": "train" if i % 10 < 8 else ("valid" if i % 10 == 8
                                                             else "test")})
    return pd.DataFrame(rows)


class TestCohortSelection:
    def test_only_training_molecules(self):
        df = splits_frame()
        cohort = P.select_cohort(df, 20, split_col="group_s0")
        train_ids = set(df.loc[df["group_s0"] == "train", "mol_id"])
        assert set(cohort["mol_id"]) <= train_ids

    def test_is_deterministic(self):
        df = splits_frame()
        a = P.select_cohort(df, 20, split_col="group_s0")
        b = P.select_cohort(df, 20, split_col="group_s0")
        assert list(a["mol_id"]) == list(b["mol_id"])

    def test_row_order_of_the_input_does_not_change_the_cohort(self):
        df = splits_frame()
        shuffled = df.sample(frac=1.0, random_state=3).reset_index(drop=True)
        assert (list(P.select_cohort(df, 20, split_col="group_s0")["mol_id"])
                == list(P.select_cohort(shuffled, 20, split_col="group_s0")["mol_id"]))

    def test_label_blind(self):
        # Flipping every label must not move a single molecule.
        df = splits_frame()
        flipped = df.assign(label=1 - df["label"])
        assert (list(P.select_cohort(df, 20, split_col="group_s0")["mol_id"])
                == list(P.select_cohort(flipped, 20, split_col="group_s0")["mol_id"]))

    def test_spans_the_size_range(self):
        df = splits_frame()
        cohort = P.select_cohort(df, 20, split_col="group_s0")
        train = df[df["group_s0"] == "train"]
        heavy = [P.molecule_properties(s)["n_heavy"] for s in train["smiles"]]
        assert cohort["n_heavy"].min() <= np.percentile(heavy, 20)
        assert cohort["n_heavy"].max() >= np.percentile(heavy, 80)

    def test_requesting_more_than_available_is_capped(self):
        df = splits_frame(30)
        cohort = P.select_cohort(df, 10_000, split_col="group_s0")
        assert 0 < len(cohort) <= (df["group_s0"] == "train").sum()

    def test_no_duplicate_structures(self):
        cohort = P.select_cohort(splits_frame(), 30, split_col="group_s0")
        assert cohort["smiles"].is_unique


class TestMoleculeProperties:
    def test_known_values(self):
        p = P.molecule_properties("CCO")
        assert p["n_heavy"] == 3 and p["charge"] == 0

    def test_charge_is_read(self):
        assert P.molecule_properties("CC[NH3+]")["charge"] == 1

    def test_bad_smiles_gives_nan_not_an_exception(self):
        import math
        assert math.isnan(P.molecule_properties("nonsense((")["n_heavy"])


def features(values: dict[str, list[float]], ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"mol_id": ids, **values})


class TestDeterminismComparison:
    ids = ["M1", "M2", "M3"]
    base = {"qm_gap_ev_mean": [3.0, 4.0, 5.0], "qm_gap_ev_sd": [0.1, 0.2, 0.0],
            "qm_gap_ev_range": [0.2, 0.4, 0.0]}

    def test_identical_runs_are_deterministic(self):
        f = features(self.base, self.ids)
        r = P.compare_runs(f, f.copy())
        assert r["deterministic"] and r["max_abs_difference"] == 0.0
        assert r["n_compared"] == 3

    def test_a_tiny_difference_fails_the_check(self):
        # 1e-6 eV is far below anything chemically meaningful and still a failure: the same
        # binary on the same geometry should return the same bits.
        f, g = features(self.base, self.ids), features(self.base, self.ids)
        g.loc[1, "qm_gap_ev_mean"] += 1e-6
        r = P.compare_runs(f, g)
        assert not r["deterministic"] and r["n_mismatched_cells"] == 1
        assert r["mismatches"][0]["mol_id"] == "M2"
        assert r["worst_by_column"]["qm_gap_ev_mean"] == pytest.approx(1e-6, rel=1e-3)

    def test_row_order_does_not_matter(self):
        f = features(self.base, self.ids)
        g = f.iloc[::-1].reset_index(drop=True)
        assert P.compare_runs(f, g)["deterministic"]

    def test_a_missing_molecule_is_a_failure_not_a_skip(self):
        f = features(self.base, self.ids)
        g = f.iloc[:2].copy()
        r = P.compare_runs(f, g)
        assert not r["deterministic"] and r["only_in_first"] == ["M3"]
        assert r["n_compared"] == 2

    def test_an_extra_molecule_is_also_a_failure(self):
        f = features(self.base, self.ids)
        g = pd.concat([f, features({k: [1.0] for k in self.base}, ["M4"])],
                      ignore_index=True)
        assert P.compare_runs(f, g)["only_in_second"] == ["M4"]

    def test_nan_in_both_runs_is_agreement(self):
        # A molecule that failed identically in both runs is reproducible, not a mismatch.
        vals = {k: list(v) for k, v in self.base.items()}
        vals["qm_gap_ev_mean"][2] = float("nan")
        f, g = features(vals, self.ids), features(vals, self.ids)
        assert P.compare_runs(f, g)["deterministic"]

    def test_nan_in_one_run_only_is_a_mismatch(self):
        vals = {k: list(v) for k, v in self.base.items()}
        f = features(self.base, self.ids)
        vals["qm_gap_ev_mean"][2] = float("nan")
        g = features(vals, self.ids)
        assert not P.compare_runs(f, g)["deterministic"]

    def test_columns_absent_from_both_are_ignored(self):
        f = features({"qm_gap_ev_mean": [1.0]}, ["M1"])
        r = P.compare_runs(f, f.copy())
        assert r["n_columns"] == 1 and r["deterministic"]


class TestJobRunner:
    def test_serial_path_calls_once_per_job(self, monkeypatch):
        jobs = [P.MoleculeJob(mol_id=f"M{i}", smiles="CCO", charge=0, n_heavy=3,
                              n_conformers=2, n_conformers_qm=1, conformer_seed=1,
                              xtb_executable="/nonexistent/xtb", scratch_dir="/tmp")
                for i in range(3)]
        seen = []
        monkeypatch.setattr(P, "run_one", lambda j: seen.append(j.mol_id) or {"mol_id": j.mol_id})
        out = P.run_jobs(jobs, workers=1)
        assert seen == ["M0", "M1", "M2"] and len(out) == 3

    def test_job_is_picklable(self):
        import pickle
        job = P.MoleculeJob(mol_id="M1", smiles="CCO", charge=0, n_heavy=3, n_conformers=2,
                            n_conformers_qm=1, conformer_seed=1, xtb_executable="xtb",
                            scratch_dir="/tmp")
        assert pickle.loads(pickle.dumps(job)) == job

    def test_missing_xtb_yields_failure_records_not_an_exception(self, tmp_path):
        job = P.MoleculeJob(mol_id="M1", smiles="CCO", charge=0, n_heavy=3, n_conformers=1,
                            n_conformers_qm=1, conformer_seed=1,
                            xtb_executable="/nonexistent/xtb", scratch_dir=str(tmp_path),
                            xtb_version=None)
        out = P.run_one(job)
        assert out["qm"] and out["qm"][0]["status"] == "missing_tool"


def grouped_splits(n: int = 400) -> pd.DataFrame:
    """Groups of 4 molecules; the partition is a property of the GROUP, as in the real file."""
    rows = []
    for i in range(n):
        gi = i // 4
        part = "train" if gi % 10 < 8 else ("valid" if gi % 10 == 8 else "test")
        rows.append({"mol_id": f"M{i:05d}", "smiles": "CCO" + "C" * (i % 5),
                     "label": i % 2, "group": f"G{gi:04d}", "group_s0": part})
    return pd.DataFrame(rows)


class TestSubsetSelection:
    def test_groups_are_never_split(self):
        df = grouped_splits()
        sub = P.select_subset_groups(df, 100, split_col="group_s0")
        for g, grp in sub.groupby("group"):
            assert len(grp) == int((df["group"] == g).sum())

    def test_original_partition_labels_are_preserved(self):
        df = grouped_splits()
        sub = P.select_subset_groups(df, 100, split_col="group_s0")
        truth = df.set_index("mol_id")["group_s0"]
        assert (sub.set_index("mol_id")["group_s0"] == truth[sub["mol_id"]].values).all()

    def test_all_three_partitions_present(self):
        sub = P.select_subset_groups(grouped_splits(), 120, split_col="group_s0")
        assert set(sub["group_s0"]) == {"train", "valid", "test"}

    def test_is_deterministic(self):
        df = grouped_splits()
        a = P.select_subset_groups(df, 100, split_col="group_s0")
        b = P.select_subset_groups(df.sample(frac=1, random_state=5), 100, split_col="group_s0")
        assert list(a["mol_id"]) == list(b["mol_id"])

    def test_label_blind(self):
        df = grouped_splits()
        flipped = df.assign(label=1 - df["label"])
        assert (list(P.select_subset_groups(df, 100, split_col="group_s0")["mol_id"])
                == list(P.select_subset_groups(flipped, 100, split_col="group_s0")["mol_id"]))

    def test_roughly_matches_the_requested_size(self):
        sub = P.select_subset_groups(grouped_splits(), 120, split_col="group_s0")
        assert 90 <= len(sub) <= 150

    def test_partition_balance_is_approximately_kept(self):
        df = grouped_splits()
        sub = P.select_subset_groups(df, 200, split_col="group_s0")
        full_share = (df["group_s0"] == "train").mean()
        sub_share = (sub["group_s0"] == "train").mean()
        assert abs(full_share - sub_share) < 0.1
