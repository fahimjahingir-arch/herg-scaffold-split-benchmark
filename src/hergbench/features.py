"""Morgan fingerprints, interpretable physicochemical descriptors and Bemis-Murcko scaffolds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import (Crippen, Descriptors, GraphDescriptors, Lipinski,
                        rdFingerprintGenerator, rdMolDescriptors)
from rdkit.Chem.Scaffolds import MurckoScaffold

ACYCLIC = "<ACYCLIC>"

DESCRIPTORS = {
    "mol_wt": Descriptors.MolWt,
    "clogp": Crippen.MolLogP,
    "tpsa": rdMolDescriptors.CalcTPSA,
    "hbd": Lipinski.NumHDonors,
    "hba": Lipinski.NumHAcceptors,
    "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds,
    "rings": rdMolDescriptors.CalcNumRings,
    "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings,
    "frac_csp3": rdMolDescriptors.CalcFractionCSP3,
    "heavy_atoms": lambda m: m.GetNumHeavyAtoms(),
    "basic_amines": lambda m: len(m.GetSubstructMatches(_BASIC_N)),
}
#: A second, disjoint block of ordinary 2D descriptors, used only as the dimension control in
#: the QM benchmark: "would adding this many *more* classical columns have helped just as
#: much?". Nothing here may duplicate a key or a value in DESCRIPTORS, or the control silently
#: becomes a no-op - a tree model splits identically on a repeated column, so the comparison
#: would collapse into the primary one. :func:`extra_descriptors` enforces the key half of
#: that, and ``benchmark.assert_distinct`` the value half.
EXTRA_DESCRIPTORS = {
    "aliphatic_rings": rdMolDescriptors.CalcNumAliphaticRings,
    "saturated_rings": rdMolDescriptors.CalcNumSaturatedRings,
    "heteroatoms": rdMolDescriptors.CalcNumHeteroatoms,
    "aromatic_heterocycles": rdMolDescriptors.CalcNumAromaticHeterocycles,
    "aliphatic_heterocycles": rdMolDescriptors.CalcNumAliphaticHeterocycles,
    "bridgehead_atoms": rdMolDescriptors.CalcNumBridgeheadAtoms,
    "spiro_atoms": rdMolDescriptors.CalcNumSpiroAtoms,
    "amide_bonds": rdMolDescriptors.CalcNumAmideBonds,
    "labute_asa": rdMolDescriptors.CalcLabuteASA,
    "mol_mr": Crippen.MolMR,
    "balaban_j": GraphDescriptors.BalabanJ,
    "bertz_ct": GraphDescriptors.BertzCT,
    "hall_kier_alpha": rdMolDescriptors.CalcHallKierAlpha,
    "kappa1": rdMolDescriptors.CalcKappa1,
    "kappa2": rdMolDescriptors.CalcKappa2,
    "kappa3": rdMolDescriptors.CalcKappa3,
    "chi0v": rdMolDescriptors.CalcChi0v,
    "chi1v": rdMolDescriptors.CalcChi1v,
    "chi2v": rdMolDescriptors.CalcChi2v,
    "heavy_atom_mol_wt": Descriptors.HeavyAtomMolWt,
    "valence_electrons": Descriptors.NumValenceElectrons,
}
assert not (set(EXTRA_DESCRIPTORS) & set(DESCRIPTORS)), "extra descriptors must be disjoint"


# aliphatic amine N not bonded to C=O/S=O/aromatic ring: crude proxy for a protonatable centre,
# the classic hERG pharmacophore element
_BASIC_N = Chem.MolFromSmarts("[NX3;H2,H1,H0;!$(N-C=[O,S,N]);!$(N-S(=O)=O);!$(N-a);!$(N#*);!$(N=*)]")


def scaffold(smiles: str, generic: bool = False) -> str:
    """Bemis-Murcko scaffold SMILES; molecules without rings get the explicit ACYCLIC label."""
    mol = Chem.MolFromSmiles(smiles)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    if generic:
        core = MurckoScaffold.MakeScaffoldGeneric(core)
    s = Chem.MolToSmiles(core)
    return s if s else ACYCLIC


def flat_smiles(smiles: str) -> str:
    """Canonical SMILES with stereochemistry removed.

    This is the grouping key that makes stereoisomers one unit. ECFP fingerprints do not encode
    stereochemistry, so two molecules sharing a flat SMILES are indistinguishable to a
    fingerprint model and must never straddle a train/test boundary.
    """
    return Chem.MolToSmiles(Chem.MolFromSmiles(smiles), isomericSmiles=False)


def morgan_fps(smiles, radius: int = 2, n_bits: int = 2048):
    """Return (uint8 bit matrix, list of RDKit ExplicitBitVect for fast Tanimoto)."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    bvs = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    X = np.zeros((len(bvs), n_bits), dtype=np.uint8)
    for i, bv in enumerate(bvs):
        DataStructs.ConvertToNumpyArray(bv, X[i])
    return X, bvs


def descriptors(smiles) -> pd.DataFrame:
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        rows.append({k: float(f(m)) for k, f in DESCRIPTORS.items()})
    return pd.DataFrame(rows)


def extra_descriptors(smiles) -> pd.DataFrame:
    """The dimension-control block: ordinary 2D descriptors disjoint from :data:`DESCRIPTORS`."""
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        rows.append({k: float(f(m)) for k, f in EXTRA_DESCRIPTORS.items()})
    return pd.DataFrame(rows)


def max_tanimoto_to_reference(query_bvs, ref_bvs) -> np.ndarray:
    """For each query fingerprint, the highest Tanimoto similarity to any reference fingerprint."""
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, ref_bvs)) for q in query_bvs])


def neighbour_profile(query_bvs, ref_bvs, thresholds=(0.3, 0.4, 0.5, 0.7)):
    """Max Tanimoto and neighbour counts for each query, in one pass over the reference set.

    ``counts[i, k]`` is the number of reference molecules at Tanimoto >= ``thresholds[k]`` from
    query ``i``. The maximum similarity is a single order statistic and says nothing about how
    many close relatives a molecule has. The counts measure the *density* of its neighbourhood,
    which is what separates a molecule sitting inside an intact analogue series from one with a
    single distant relative at the same max similarity.
    """
    thr = np.asarray(thresholds, dtype=float)
    mx = np.zeros(len(query_bvs), dtype=float)
    counts = np.zeros((len(query_bvs), len(thr)), dtype=np.int32)
    for i, q in enumerate(query_bvs):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(q, ref_bvs), dtype=float)
        if sims.size:
            mx[i] = sims.max()
            counts[i] = (sims[:, None] >= thr[None, :]).sum(axis=0)
    return mx, counts
