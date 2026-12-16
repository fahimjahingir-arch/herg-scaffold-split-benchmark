"""xTB adapter: parsing a real output, validation that must fail, caching, and tool absence.

The fixture in ``tests/fixtures/xtb_gfn2_water.out`` is an actual GFN2-xTB 6.8.0 log produced
on this machine, not a hand-written imitation: a parser tested only against text the test
author invented will pass while failing on the real format.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hergbench import qm

FIXTURE = Path(__file__).parent / "fixtures" / "xtb_gfn2_water.out"


@pytest.fixture(scope="module")
def water_log() -> str:
    return FIXTURE.read_text(encoding="utf-8")


class TestParseRealOutput:
    def test_known_quantities(self, water_log):
        r = qm.parse_output(water_log, mol_id="h2o", charge=0)
        assert r.status == qm.OK and r.ok
        assert r.xtb_version == "6.8.0"
        assert r.gap_ev == pytest.approx(14.6459, abs=1e-3)
        assert r.homo_ev == pytest.approx(-12.1801, abs=1e-3)
        assert r.lumo_ev == pytest.approx(2.4658, abs=1e-3)
        assert r.total_energy_eh == pytest.approx(-5.070325, abs=1e-5)
        assert r.normal_termination is True

    def test_gap_equals_lumo_minus_homo(self, water_log):
        r = qm.parse_output(water_log, mol_id="h2o")
        assert r.lumo_ev - r.homo_ev == pytest.approx(r.gap_ev, abs=1e-2)

    def test_partial_charges_sum_to_formal_charge(self, water_log):
        r = qm.parse_output(water_log, mol_id="h2o", charge=0)
        assert r.n_atoms_parsed == 3
        assert r.q_sum == pytest.approx(0.0, abs=0.02)
        assert r.q_min == pytest.approx(-0.563, abs=1e-3)   # oxygen
        assert r.q_max == pytest.approx(0.282, abs=1e-3)    # hydrogens

    def test_dipole_is_the_total_not_a_component(self, water_log):
        # The "full:" row is "x y z tot"; taking the wrong column gives -0.896 (the z
        # component) instead of 2.278 Debye, and nothing downstream would notice.
        assert qm.parse_dipole(water_log) == pytest.approx(2.278, abs=1e-3)

    def test_dipole_absent_returns_none(self):
        assert qm.parse_dipole("no dipole block here") is None


class TestValidationFailsLoudly:
    def test_charge_mismatch_is_rejected(self, water_log):
        # Same log, but claimed to be a cation: the charge sum check must catch it.
        r = qm.parse_output(water_log, mol_id="h2o", charge=1)
        assert r.status == qm.UNPARSEABLE and "expected +1" in r.error

    def test_truncated_output_is_unparseable(self, water_log):
        r = qm.parse_output(water_log[: len(water_log) // 3], mol_id="h2o")
        assert r.status == qm.UNPARSEABLE
        assert r.homo_ev is None or r.gap_ev is None

    def test_missing_normal_termination_is_not_converged(self, water_log):
        # This is xtb's real failure wording, and it contains "normal termination of xtb" as a
        # substring: a parser matching that substring calls every failed run a success.
        text = water_log.replace("normal termination of xtb", "abnormal termination of xtb")
        r = qm.parse_output(text, mol_id="h2o")
        assert r.status == qm.NOT_CONVERGED and r.normal_termination is False

    def test_inconsistent_gap_is_rejected(self, water_log):
        import re
        text = re.sub(r"HOMO-LUMO gap\s+[\d.]+\s*eV", "HOMO-LUMO gap   9.000000 eV",
                      water_log, count=1)
        r = qm.parse_output(text, mol_id="h2o")
        assert r.status == qm.UNPARSEABLE and "!=" in r.error

    def test_total_energy_is_parsed_but_not_a_feature(self, water_log):
        # Provenance only: absolute GFN2 energies are not comparable across formulas.
        r = qm.parse_output(water_log, mol_id="h2o")
        assert r.total_energy_eh is not None
        assert "total_energy_eh" not in qm_feature_names()


def qm_feature_names() -> list[str]:
    from hergbench import qm_features
    return list(qm_features.FEATURE_NAMES)


class TestOrbitalTableVariants:
    """xtb does not always print the LUMO occupation column; both forms are real output."""

    HEADER = "xtb version 6.8.0\n"
    TAIL = ("\n     #   Z          covCN         q      C6AA      \u03b1(0)\n"
            "     1   8 O        1.611    -0.563    24.325     6.657\n"
            "     2   1 H        0.806     0.282     0.779     1.386\n"
            "     3   1 H        0.806     0.282     0.779     1.386\n"
            "normal termination of xtb\n")

    def _log(self, lumo_line: str, gap: float) -> str:
        return (self.HEADER
                + "        87        2.0000           -0.3395954              -9.2409 (HOMO)\n"
                + lumo_line
                + f"\n         :: HOMO-LUMO gap              {gap:.12f} eV    ::\n"
                + self.TAIL)

    def test_lumo_without_occupation_column(self):
        log = self._log("        88                          -0.3093479              -8.4178 (LUMO)",
                        0.8231)
        r = qm.parse_output(log, mol_id="x", charge=0)
        assert r.ok and r.lumo_ev == pytest.approx(-8.4178, abs=1e-3)

    def test_lumo_with_explicit_zero_occupation(self):
        # The form that broke the first parser: three floats instead of two.
        log = self._log("        88        0.0000           -0.3093479              -8.4178 (LUMO)",
                        0.8231)
        r = qm.parse_output(log, mol_id="x", charge=0)
        assert r.ok and r.lumo_ev == pytest.approx(-8.4178, abs=1e-3)
        assert r.homo_ev == pytest.approx(-9.2409, abs=1e-3)

    def test_ev_not_hartree_is_taken(self):
        # -0.3093 Eh and -8.4178 eV are the same number in different units; picking the
        # wrong column would silently produce features 27x too small.
        log = self._log("        88        0.0000           -0.3093479              -8.4178 (LUMO)",
                        0.8231)
        assert qm.parse_output(log, mol_id="x").lumo_ev < -1.0


class TestCacheKey:
    base = dict(smiles="CCO", charge=0, uhf=0, method="gfn2", solvent=None,
                xyz="3\n\nO 0 0 0\n", tool_version="6.8.0")

    def test_same_inputs_same_key(self):
        assert qm.cache_key(**self.base) == qm.cache_key(**self.base)

    @pytest.mark.parametrize("field,value", [
        ("charge", 1), ("uhf", 2), ("method", "gfn1"), ("solvent", "water"),
        ("tool_version", "6.7.1"), ("xyz", "3\n\nO 0 0 0.1\n"),
    ])
    def test_every_answer_changing_input_changes_the_key(self, field, value):
        assert qm.cache_key(**{**self.base, field: value}) != qm.cache_key(**self.base)

    def test_settings_are_part_of_the_key(self):
        assert qm.cache_key(**self.base, settings={"acc": 0.2}) != qm.cache_key(**self.base)


class TestRunnerBehaviour:
    def test_missing_executable_never_fabricates_a_result(self, tmp_path):
        def runner(*a, **k):
            raise FileNotFoundError("no such file")
        r = qm.run_xtb("1\n\nH 0 0 0\n", mol_id="x", work_dir=tmp_path,
                       executable="/nonexistent/xtb", runner=runner)
        assert r.status == qm.MISSING_TOOL and r.gap_ev is None

    def test_timeout_is_recorded_not_raised(self, tmp_path, water_log):
        calls = {"n": 0}

        def runner(cmd, **k):
            calls["n"] += 1
            if "--version" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "xtb version 6.8.0", "")
            raise subprocess.TimeoutExpired(cmd, k.get("timeout", 1))
        r = qm.run_xtb("1\n\nH 0 0 0\n", mol_id="x", work_dir=tmp_path, executable="xtb",
                       timeout=5, runner=runner)
        assert r.status == qm.TIMEOUT and r.seconds is not None

    def test_nonzero_exit_is_recorded(self, tmp_path):
        def runner(cmd, **k):
            if "--version" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "xtb version 6.8.0", "")
            return subprocess.CompletedProcess(cmd, 2, "", "boom")
        r = qm.run_xtb("1\n\nH 0 0 0\n", mol_id="x", work_dir=tmp_path, executable="xtb",
                       runner=runner)
        assert r.status == qm.NONZERO_EXIT and "exit 2" in r.error

    def test_successful_run_is_parsed_and_logged(self, tmp_path, water_log):
        def runner(cmd, **k):
            if "--version" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "xtb version 6.8.0", "")
            return subprocess.CompletedProcess(cmd, 0, water_log, "")
        r = qm.run_xtb("3\n\nO 0 0 0\n", mol_id="h2o", work_dir=tmp_path, executable="xtb",
                       runner=runner)
        assert r.ok and r.dipole_debye == pytest.approx(2.278, abs=1e-3)
        assert (tmp_path / "h2o.out").exists() and (tmp_path / "h2o.xyz").exists()
        assert r.cache_key

    def test_charge_and_uhf_reach_the_command_line(self, tmp_path, water_log):
        seen = {}

        def runner(cmd, **k):
            if "--version" in cmd:
                return subprocess.CompletedProcess(cmd, 0, "xtb version 6.8.0", "")
            seen["cmd"], seen["env"] = cmd, k.get("env", {})
            return subprocess.CompletedProcess(cmd, 0, water_log, "")
        qm.run_xtb("3\n\nO 0 0 0\n", mol_id="h2o", work_dir=tmp_path, executable="xtb",
                   charge=1, uhf=1, solvent="water", threads=1, runner=runner)
        assert "--chrg" in seen["cmd"] and seen["cmd"][seen["cmd"].index("--chrg") + 1] == "1"
        assert "--uhf" in seen["cmd"] and seen["cmd"][seen["cmd"].index("--uhf") + 1] == "1"
        assert "--alpb" in seen["cmd"]
        # Threads are bounded explicitly so per-molecule timings mean something.
        assert seen["env"]["OMP_NUM_THREADS"] == "1"

    def test_tool_version_returns_none_when_absent(self):
        def runner(*a, **k):
            raise FileNotFoundError
        assert qm.tool_version("/nonexistent/xtb", runner=runner) is None
