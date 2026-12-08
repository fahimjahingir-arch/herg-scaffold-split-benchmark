"""Molecule standardization and deduplication with an explicit audit trail.

Policy (applied in this order):
1. parse SMILES; unparsable rows are dropped (reason ``invalid_smiles``);
2. RDKit Cleanup, keep the largest organic fragment (strips salts/solvents), neutralize charges;
3. canonical *isomeric* SMILES is the molecule key (stereoisomers stay distinct);
4. rows sharing a key with identical labels are merged; keys with conflicting labels are dropped;
5. stereoisomers that collapse to the same flat SMILES are counted (not merged) so the
   scaffold-split audit can report them.
Tautomer canonicalization is not applied (slow and can change scaffolds); this is a documented
limitation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")


@dataclass
class Standardizer:
    _chooser: object = field(default_factory=lambda: rdMolStandardize.LargestFragmentChooser(preferOrganic=True))
    _uncharger: object = field(default_factory=rdMolStandardize.Uncharger)

    def __call__(self, smiles: str) -> tuple[str | None, str]:
        """Return (canonical isomeric SMILES, status). Status is 'ok' or a failure reason."""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, "invalid_smiles"
        try:
            mol = rdMolStandardize.Cleanup(mol)
            mol = self._chooser.choose(mol)
            mol = self._uncharger.uncharge(mol)
            Chem.SanitizeMol(mol)
        except Exception:  # RDKit raises several exception types on pathological input
            return None, "standardization_failed"
        if mol.GetNumHeavyAtoms() == 0:
            return None, "no_heavy_atoms"
        return Chem.MolToSmiles(mol, isomericSmiles=True), "ok"


def curate(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Standardize and deduplicate. Returns (clean table, audit dict).

    Clean columns: mol_id, smiles (canonical isomeric), label, n_source_rows, source_ids.
    """
    std = Standardizer()
    res = [std(s) for s in raw["smiles"]]
    work = raw.copy()
    work["canonical"] = [r[0] for r in res]
    work["status"] = [r[1] for r in res]
    n_changed = int(((work["status"] == "ok") & (work["canonical"] != work["smiles"])).sum())
    ok = work[(work["status"] == "ok") & work["label"].notna()].copy()
    ok["label"] = ok["label"].astype(int)

    per_key = ok.groupby("canonical").agg(n_labels=("label", "nunique"), label=("label", "first"),
                                          n_source_rows=("label", "size"),
                                          source_ids=("source_id", lambda s: ";".join(s)))
    conflicts = per_key[per_key["n_labels"] > 1]
    clean = per_key[per_key["n_labels"] == 1].drop(columns="n_labels").reset_index()
    clean = clean.rename(columns={"canonical": "smiles"})
    clean.insert(0, "mol_id", [f"M{i:05d}" for i in range(len(clean))])

    flat = clean["smiles"].map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s), isomericSmiles=False))
    stereo_groups = clean.groupby(flat)["label"].agg(["size", "nunique"])
    audit = {
        "input_rows": int(len(raw)),
        "missing_label_rows": int(raw["label"].isna().sum()),
        "failed_by_reason": work.loc[work["status"] != "ok", "status"].value_counts().to_dict(),
        "smiles_changed_by_standardization": n_changed,
        "duplicate_rows_merged": int((per_key.loc[per_key["n_labels"] == 1, "n_source_rows"] - 1).sum()),
        "conflicting_label_keys_dropped": int(len(conflicts)),
        "rows_in_conflicting_keys": int(conflicts["n_source_rows"].sum()),
        "unique_molecules": int(len(clean)),
        "stereo_collapsed_groups": int((stereo_groups["size"] > 1).sum()),
        "stereo_collapsed_groups_with_label_disagreement": int((stereo_groups["nunique"] > 1).sum()),
        "label_counts": {str(k): int(v) for k, v in clean["label"].value_counts().sort_index().items()},
    }
    return clean, audit
