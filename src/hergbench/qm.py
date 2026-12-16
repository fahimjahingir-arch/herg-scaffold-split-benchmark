"""GFN2-xTB adapter: run it, parse it, cache it - and refuse to guess when it is absent.

Three rules this module enforces, because each is a way QM features silently become fiction:

1. **No silent substitution.** If the configured xTB executable is missing or does not report
   a version, every call returns a failure record. Nothing falls back to a cheaper method,
   and no feature is produced from a partial run.
2. **Total energies are never compared across molecules.** ``total_energy_eh`` is parsed and
   recorded for provenance, but :func:`descriptors` does not expose it as a feature: an
   absolute GFN2 energy scales with composition, so across different molecular formulas it
   measures size, not stability.
3. **Failures are data.** Timeouts, non-convergence and non-zero exits are returned with a
   code and kept in the coverage table, never dropped.

Units as parsed: orbital energies and the gap in **eV**, dipole in **Debye**, total energy in
**hartree**. The gas-phase and implicit-solvent (ALPB) protocols are distinct and are recorded
in the cache key, never mixed in one feature column.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

#: Parsed from the summary block; the orbital table is used for HOMO and LUMO separately.
_RE_GAP = re.compile(r"HOMO-LUMO gap\s+(-?\d+\.\d+)\s*eV", re.IGNORECASE)
_RE_TOTAL = re.compile(r"total energy\s+(-?\d+\.\d+)\s*Eh", re.IGNORECASE)
# The orbital table prints "index [occupation] E_hartree E_eV (HOMO|LUMO)". The occupation
# column is present for HOMO, and for LUMO it is sometimes printed as 0.0000 and sometimes
# omitted entirely - a variation found in this project's own pilot, where a LUMO line with an
# explicit 0.0000 made a two-float pattern fail. Both forms must parse, and the eV value is
# always the last float before the label.
_RE_HOMO = re.compile(r"^\s*\d+\s+(?:\d+\.\d+\s+)?(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*\(HOMO\)", re.M)
_RE_LUMO = re.compile(r"^\s*\d+\s+(?:\d+\.\d+\s+)?(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*\(LUMO\)", re.M)
_RE_CHARGE_ROW = re.compile(r"^\s*\d+\s+\d+\s+[A-Za-z]{1,2}\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+"
                            r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$", re.M)
# xtb prints "abnormal termination of xtb" when it fails, so a naive substring match on
# "normal termination" reports every failure as a success. The lookbehind is the whole point.
_RE_NORMAL = re.compile(r"(?<![a-z])normal termination of xtb", re.IGNORECASE)
_RE_VERSION = re.compile(r"xtb version\s+(\S+)")

#: Failure codes recorded in the coverage table.
OK, MISSING_TOOL, TIMEOUT, NONZERO_EXIT, UNPARSEABLE, NOT_CONVERGED = (
    "ok", "missing_tool", "timeout", "nonzero_exit", "unparseable", "not_converged")


@dataclass
class XtbResult:
    """One GFN2-xTB calculation: what was asked, what came back, and whether to trust it."""

    mol_id: str
    status: str
    conf_index: int = 0
    charge: int = 0
    uhf: int = 0
    method: str = "gfn2"
    solvent: str | None = None
    homo_ev: float | None = None
    lumo_ev: float | None = None
    gap_ev: float | None = None
    dipole_debye: float | None = None
    total_energy_eh: float | None = None
    q_max: float | None = None
    q_min: float | None = None
    q_sum: float | None = None
    n_atoms_parsed: int = 0
    normal_termination: bool = False
    seconds: float | None = None
    xtb_version: str | None = None
    error: str = ""
    cache_key: str = ""

    @property
    def ok(self) -> bool:
        return self.status == OK

    def as_record(self) -> dict:
        return asdict(self)


def parse_output(text: str, *, mol_id: str = "", charge: int = 0) -> XtbResult:
    """Parse an xTB stdout log. Validation is part of parsing, not a later step.

    The charge consistency check is the important one: Mulliken-style partial charges must sum
    to the molecule's formal charge. If they do not, the atom block was misread or the
    calculation was run on a different species than intended, and the result is unusable even
    though every individual number looks plausible.
    """
    res = XtbResult(mol_id=mol_id, status=UNPARSEABLE, charge=charge)
    if m := _RE_VERSION.search(text):
        res.xtb_version = m.group(1)
    res.normal_termination = bool(_RE_NORMAL.search(text))

    if m := _RE_GAP.search(text):
        res.gap_ev = float(m.group(1))
    if m := _RE_TOTAL.search(text):
        res.total_energy_eh = float(m.group(1))
    if m := _RE_HOMO.search(text):
        res.homo_ev = float(m.group(2))
    if m := _RE_LUMO.search(text):
        res.lumo_ev = float(m.group(2))

    charges = [float(row[1]) for row in _RE_CHARGE_ROW.findall(text)]
    if charges:
        res.n_atoms_parsed = len(charges)
        res.q_max, res.q_min = max(charges), min(charges)
        res.q_sum = float(sum(charges))

    if res.gap_ev is None or res.homo_ev is None or res.lumo_ev is None:
        res.error = "missing HOMO/LUMO/gap in output"
        return res
    if res.q_sum is not None and abs(res.q_sum - charge) > 0.05:
        res.status, res.error = UNPARSEABLE, (
            f"partial charges sum to {res.q_sum:+.3f}, expected {charge:+d}")
        return res
    if not res.normal_termination:
        res.status, res.error = NOT_CONVERGED, "no normal termination line"
        return res
    # The gap must equal LUMO - HOMO; if it does not, two different blocks were parsed.
    if abs((res.lumo_ev - res.homo_ev) - res.gap_ev) > 0.01:
        res.status, res.error = UNPARSEABLE, (
            f"gap {res.gap_ev:.4f} != LUMO-HOMO {res.lumo_ev - res.homo_ev:.4f}")
        return res
    res.status = OK
    return res


def parse_dipole(text: str) -> float | None:
    """Total dipole in Debye, from the ``molecular dipole`` block's ``full:`` row.

    The block prints x, y, z and then the total; the ``q only:`` row above it has no total, so
    a parser that takes the last number of the first matching line gets a z-component instead.
    """
    block = text.split("molecular dipole:")
    if len(block) < 2:
        return None
    for line in block[1].splitlines():
        if line.strip().startswith("full:"):
            parts = line.split()
            if len(parts) >= 5:
                return float(parts[-1])
    return None


def cache_key(*, smiles: str, charge: int, uhf: int, method: str, solvent: str | None,
              xyz: str, tool_version: str, settings: dict | None = None) -> str:
    """Stable key over everything that can change the answer.

    Geometry is included as a hash of the coordinate block, so a re-embedded conformer is a
    different key: two runs that differ only in geometry are different calculations, and a
    cache that ignored that would serve the wrong energy.
    """
    payload = json.dumps({"smiles": smiles, "charge": charge, "uhf": uhf, "method": method,
                          "solvent": solvent, "tool": tool_version,
                          "geometry": hashlib.sha256(xyz.encode()).hexdigest(),
                          "settings": settings or {}}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def tool_version(executable: str, *, runner=subprocess.run, timeout: int = 60) -> str | None:
    """Version string, or None when the executable is absent or unusable."""
    try:
        p = runner([executable, "--version"], capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None
    m = _RE_VERSION.search((p.stdout or "") + (p.stderr or ""))
    return m.group(1) if m else None


def run_xtb(xyz: str, *, mol_id: str, work_dir: Path, executable: str, charge: int = 0,
            uhf: int = 0, method: str = "gfn2", solvent: str | None = None,
            opt: bool = False, timeout: int = 600, threads: int = 1,
            version: str | None = None, runner=subprocess.run) -> XtbResult:
    """Run one calculation in its own directory and parse the result.

    ``threads`` is passed through the environment and defaults to 1: the pilot's purpose is to
    measure per-molecule cost, and an unbounded OpenMP pool makes that measurement meaningless
    as well as oversubscribing the machine.
    """
    import os
    if version is None:
        version = tool_version(executable, runner=runner)
    if version is None:
        return XtbResult(mol_id=mol_id, status=MISSING_TOOL, charge=charge, uhf=uhf,
                         method=method, solvent=solvent,
                         error=f"xtb not runnable at {executable!r}")
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    xyz_path = work_dir / f"{mol_id}.xyz"
    xyz_path.write_text(xyz, encoding="utf-8")

    # xtb takes the Hamiltonian as "--gfn 2"; the method string carries the number.
    cmd = [executable, xyz_path.name, "--gfn", method.replace("gfn", ""),
           "--chrg", str(charge), "--uhf", str(uhf)]
    if opt:
        cmd.append("--opt")
    if solvent:
        cmd += ["--alpb", solvent]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
           "OMP_STACKSIZE": "1G"}

    started = time.time()
    try:
        p = runner(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(work_dir),
                   env=env)
    except subprocess.TimeoutExpired:
        return XtbResult(mol_id=mol_id, status=TIMEOUT, charge=charge, uhf=uhf, method=method,
                         solvent=solvent, seconds=time.time() - started, xtb_version=version,
                         error=f"timed out after {timeout}s")
    elapsed = time.time() - started
    text = (p.stdout or "") + "\n" + (p.stderr or "")
    (work_dir / f"{mol_id}.out").write_text(text, encoding="utf-8")
    if p.returncode != 0:
        return XtbResult(mol_id=mol_id, status=NONZERO_EXIT, charge=charge, uhf=uhf,
                         method=method, solvent=solvent, seconds=elapsed,
                         xtb_version=version, error=f"exit {p.returncode}")
    res = parse_output(text, mol_id=mol_id, charge=charge)
    res.uhf, res.method, res.solvent = uhf, method, solvent
    res.seconds, res.xtb_version = elapsed, version
    res.dipole_debye = parse_dipole(text)
    res.cache_key = cache_key(smiles="", charge=charge, uhf=uhf, method=method,
                              solvent=solvent, xyz=xyz, tool_version=version)
    return res
