"""Deterministic 3D conformer generation, as the input stage for any QM feature.

Scope and limits, stated once here because they govern every number downstream:

* conformers are **gas-phase minima of a force field**, not bound conformations. Nothing in
  this module says anything about what a molecule looks like in the hERG pore.
* geometries are generated from the **neutralized** curated SMILES (see ``curate``), which is
  a modelling choice, not a physiological state. Protonation variants are a separate,
  prespecified comparison, not a silent default.
* generation is seeded and the seed is recorded. ETKDGv3 is deterministic for a fixed seed,
  RDKit version and input molecule; the RDKit version is therefore part of the cache key.

Energies are reported in **kcal/mol** and are **force-field** energies (MMFF94s, or UFF where
MMFF is not parameterized for the molecule). They are never comparable with the QM total
energies produced by ``qm``; mixing the two is the mistake this docstring exists to prevent.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

#: Force fields tried, in order. UFF is a fallback and is always flagged in the record.
MMFF_VARIANT = "MMFF94s"


@dataclass
class ConformerSet:
    """Generated conformers for one molecule, with everything needed to audit them."""

    mol_id: str
    smiles: str
    n_requested: int
    n_embedded: int
    n_kept: int
    force_field: str                 # "MMFF94s", "UFF", or "none" when optimization failed
    used_fallback: bool
    converged: list[bool] = field(default_factory=list)
    energies_kcal: list[float] = field(default_factory=list)
    rmsd_threshold: float = 0.5
    seed: int = 0
    n_rotatable: int | None = None
    formal_charge: int = 0
    n_atoms_with_h: int = 0
    status: str = "ok"
    error: str = ""
    mol: object = field(default=None, repr=False, compare=False)

    @property
    def relative_energies_kcal(self) -> list[float]:
        """Conformer energies relative to this molecule's lowest, in kcal/mol.

        Relative energies are meaningful **within one molecule and one species**; absolute
        force-field energies are not comparable across molecules at all.
        """
        if not self.energies_kcal:
            return []
        lo = min(self.energies_kcal)
        return [e - lo for e in self.energies_kcal]

    def as_record(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if k != "mol"}
        d["relative_energies_kcal"] = self.relative_energies_kcal
        return d


def _embed_params(seed: int, prune_rms: float):
    p = AllChem.ETKDGv3()
    p.randomSeed = int(seed)
    p.pruneRmsThresh = float(prune_rms)
    p.useSmallRingTorsions = True
    p.enforceChirality = True
    return p


def generate(mol_id: str, smiles: str, *, n_conformers: int = 5, seed: int = 0xC0FFEE,
             prune_rms: float = 0.5, max_iters: int = 500) -> ConformerSet:
    """Embed and optimize up to ``n_conformers`` conformers for one SMILES.

    Failures are returned as a record with ``status`` set, never raised: a molecule that
    cannot be embedded is a datum about coverage, and silently dropping it would bias the
    cohort toward small rigid molecules.
    """
    base = ConformerSet(mol_id=mol_id, smiles=smiles, n_requested=n_conformers,
                        n_embedded=0, n_kept=0, force_field="none", used_fallback=False,
                        rmsd_threshold=prune_rms, seed=seed)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        base.status, base.error = "parse_failed", "MolFromSmiles returned None"
        return base
    base.formal_charge = Chem.GetFormalCharge(mol)
    base.n_rotatable = rdMolDescriptors.CalcNumRotatableBonds(mol)
    mol = Chem.AddHs(mol)
    base.n_atoms_with_h = mol.GetNumAtoms()

    ids = AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=_embed_params(seed,
                                                                                      prune_rms))
    base.n_embedded = len(ids)
    if not ids:
        base.status, base.error = "embed_failed", "ETKDGv3 produced no conformers"
        return base

    energies, converged, field_used, fallback = [], [], MMFF_VARIANT, False
    if AllChem.MMFFHasAllMoleculeParams(mol):
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant=MMFF_VARIANT)
        for cid in ids:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=cid)
            converged.append(ff.Minimize(maxIts=max_iters) == 0)
            energies.append(float(ff.CalcEnergy()))
    elif AllChem.UFFHasAllMoleculeParams(mol):
        field_used, fallback = "UFF", True
        for cid in ids:
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=cid)
            converged.append(ff.Minimize(maxIts=max_iters) == 0)
            energies.append(float(ff.CalcEnergy()))
    else:
        field_used = "none"
        base.status = "no_force_field"

    base.force_field, base.used_fallback = field_used, fallback
    base.energies_kcal, base.converged = energies, converged
    base.n_kept = len(ids)
    base.mol = mol
    return base


def lowest_energy_conformer_id(cset: ConformerSet) -> int | None:
    """Conformer id of the lowest force-field energy, or None when none was optimized."""
    if not cset.energies_kcal:
        return None
    return int(np.argmin(cset.energies_kcal))


def to_xyz(cset: ConformerSet, conf_index: int = 0) -> str:
    """One conformer as an XYZ block, in angstrom, with the molecule's charge in the comment.

    Atom order follows the RDKit molecule with explicit hydrogens and is stable for a fixed
    input SMILES and RDKit version; the QM layer relies on that ordering when it maps atomic
    charges back onto atoms.
    """
    if cset.mol is None or cset.n_kept == 0:
        raise ValueError(f"{cset.mol_id}: no conformer to export")
    conf = cset.mol.GetConformer(int(conf_index))
    lines = [str(cset.mol.GetNumAtoms()),
             f"{cset.mol_id} conf={conf_index} charge={cset.formal_charge} "
             f"ff={cset.force_field}"]
    for atom in cset.mol.GetAtoms():
        p = conf.GetAtomPosition(atom.GetIdx())
        lines.append(f"{atom.GetSymbol():2s} {p.x: .8f} {p.y: .8f} {p.z: .8f}")
    return "\n".join(lines) + "\n"
