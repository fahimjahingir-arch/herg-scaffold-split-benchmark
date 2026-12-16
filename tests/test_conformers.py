"""Conformer generation and QM feature assembly: determinism, failures, and size controls."""
from __future__ import annotations

import math

import pytest
from rdkit import Chem

from hergbench import conformers as C
from hergbench import qm_features as QF

ETHANOL = "CCO"
# A molecule RDKit parses but MMFF94 does not fully parameterize is hard to guarantee across
# RDKit versions, so the fallback path is tested through the flag rather than by finding one.
CHARGED = "CC[NH3+]"


class TestGeneration:
    def test_same_seed_same_coordinates(self):
        a = C.generate("m1", ETHANOL, n_conformers=3, seed=7)
        b = C.generate("m1", ETHANOL, n_conformers=3, seed=7)
        assert a.n_kept == b.n_kept > 0
        assert C.to_xyz(a, 0) == C.to_xyz(b, 0)

    def test_energies_are_recorded_with_a_named_force_field(self):
        cs = C.generate("m1", ETHANOL, n_conformers=3, seed=7)
        assert cs.force_field in ("MMFF94s", "UFF")
        assert len(cs.energies_kcal) == cs.n_kept
        assert all(isinstance(e, float) for e in cs.energies_kcal)

    def test_relative_energies_start_at_zero(self):
        cs = C.generate("m1", "CCCCO", n_conformers=4, seed=1)
        rel = cs.relative_energies_kcal
        assert min(rel) == pytest.approx(0.0, abs=1e-9)
        assert all(r >= -1e-9 for r in rel)

    def test_hydrogens_are_explicit(self):
        cs = C.generate("m1", ETHANOL, n_conformers=1, seed=7)
        # C2H6O: 9 atoms with explicit hydrogens, 3 without.
        assert cs.n_atoms_with_h == 9
        assert C.to_xyz(cs, 0).splitlines()[0] == "9"

    def test_formal_charge_is_carried_into_the_xyz_comment(self):
        cs = C.generate("cation", CHARGED, n_conformers=1, seed=3)
        assert cs.formal_charge == 1
        assert "charge=1" in C.to_xyz(cs, 0).splitlines()[1]

    def test_unparseable_smiles_is_a_record_not_an_exception(self):
        cs = C.generate("bad", "not_a_smiles", n_conformers=2)
        assert cs.status == "parse_failed" and cs.n_kept == 0

    def test_exporting_without_a_conformer_raises(self):
        cs = C.generate("bad", "not_a_smiles", n_conformers=2)
        with pytest.raises(ValueError):
            C.to_xyz(cs, 0)

    def test_xyz_atom_order_matches_the_molecule(self):
        cs = C.generate("m1", ETHANOL, n_conformers=1, seed=7)
        symbols = [line.split()[0] for line in C.to_xyz(cs, 0).splitlines()[2:]]
        assert symbols == [a.GetSymbol() for a in cs.mol.GetAtoms()]

    def test_lowest_energy_conformer_is_the_minimum(self):
        cs = C.generate("m1", "CCCCCO", n_conformers=5, seed=11)
        idx = C.lowest_energy_conformer_id(cs)
        assert cs.energies_kcal[idx] == pytest.approx(min(cs.energies_kcal))

    def test_record_is_json_friendly(self):
        rec = C.generate("m1", ETHANOL, n_conformers=2, seed=7).as_record()
        assert "mol" not in rec and "relative_energies_kcal" in rec


class FakeResult:
    """Stand-in for an XtbResult, so feature assembly is tested without running xTB."""

    def __init__(self, ok=True, homo=-9.0, lumo=-0.5, gap=8.5, dipole=2.0,
                 q_max=0.3, q_min=-0.4, status="ok"):
        self.ok, self.status = ok, status
        self.homo_ev, self.lumo_ev, self.gap_ev = homo, lumo, gap
        self.dipole_debye, self.q_max, self.q_min = dipole, q_max, q_min


class TestFeatures:
    def test_single_conformer_features(self):
        f = QF.single_conformer_features(FakeResult(), n_heavy_atoms=12)
        assert f["qm_gap_ev"] == 8.5
        assert f["qm_q_span"] == pytest.approx(0.7)
        assert f["qm_n_heavy_atoms"] == 12.0 and f["qm_n_conformers_used"] == 1.0

    def test_failed_result_gives_nan_not_zero(self):
        # Zero is a valid dipole; using it for "missing" would be a silent lie.
        f = QF.single_conformer_features(FakeResult(ok=False, status="timeout"),
                                         n_heavy_atoms=5)
        assert all(math.isnan(f[k]) for k in QF.SINGLE_FEATURES)
        assert f["qm_n_conformers_used"] == 0.0

    def test_total_energy_is_not_a_feature(self):
        assert not any("total_energy" in n for n in QF.FEATURE_NAMES)

    def test_size_control_is_always_present(self):
        assert "qm_n_heavy_atoms" in QF.FEATURE_NAMES
        assert "qm_n_heavy_atoms" in QF.ensemble_feature_names()

    def test_ensemble_summary_keeps_the_spread(self):
        rs = [FakeResult(gap=8.0), FakeResult(gap=9.0), FakeResult(gap=10.0)]
        f = QF.ensemble_features(rs, n_heavy_atoms=20)
        assert f["qm_gap_ev_mean"] == pytest.approx(9.0)
        assert f["qm_gap_ev_range"] == pytest.approx(2.0)
        assert f["qm_gap_ev_sd"] > 0
        assert f["qm_n_conformers_used"] == 3.0

    def test_rigid_molecule_has_zero_spread_not_missing(self):
        f = QF.ensemble_features([FakeResult(gap=8.0)], n_heavy_atoms=10)
        assert f["qm_gap_ev_sd"] == 0.0 and f["qm_gap_ev_range"] == 0.0

    def test_failed_conformers_are_excluded_but_counted(self):
        rs = [FakeResult(gap=8.0), FakeResult(ok=False, status="nonzero_exit")]
        f = QF.ensemble_features(rs, n_heavy_atoms=10)
        assert f["qm_gap_ev_mean"] == pytest.approx(8.0)
        assert f["qm_n_conformers_used"] == 1.0

    def test_all_failed_gives_nan_summaries(self):
        f = QF.ensemble_features([FakeResult(ok=False, status="timeout")], n_heavy_atoms=10)
        assert math.isnan(f["qm_gap_ev_mean"]) and f["qm_n_conformers_used"] == 0.0


class TestCoverage:
    def test_counts_by_status(self):
        recs = [FakeResult(), FakeResult(), FakeResult(ok=False, status="timeout"),
                FakeResult(ok=False, status="nonzero_exit")]
        cov = QF.coverage_table(recs)
        assert cov == {"n": 4, "n_ok": 2, "coverage": 0.5,
                       "by_status": {"nonzero_exit": 1, "ok": 2, "timeout": 1}}

    def test_empty_is_zero_coverage_not_a_crash(self):
        assert QF.coverage_table([])["coverage"] == 0.0
