"""New starter prototype (2026-12-08). No historical or experimental results claimed.

Input: CSV with columns smiles,label (binary 0/1).
Requires RDKit, numpy, pandas, scikit-learn.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit, train_test_split


def prepare(df: pd.DataFrame):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    if not set(df["label"].dropna().unique()).issubset({0, 1}):
        raise ValueError("Labels must use 0/1, with missing labels excluded.")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []
    invalid = 0
    for row in df[["smiles", "label"]].dropna().itertuples(index=False):
        mol = Chem.MolFromSmiles(str(row.smiles))
        if mol is None:
            invalid += 1
            continue
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol) or "<ACYCLIC>"
        rows.append((canonical, int(row.label), scaffold,
                     gen.GetFingerprintAsNumPy(mol)))
    clean = pd.DataFrame(rows, columns=["smiles", "label", "scaffold", "fp"])
    if clean.empty:
        raise ValueError("No valid labeled molecules.")
    conflicts = clean.groupby("smiles")["label"].nunique()
    bad = conflicts[conflicts > 1].index
    clean = clean[~clean.smiles.isin(bad)].drop_duplicates("smiles").reset_index(drop=True)
    if clean.label.nunique() != 2:
        raise ValueError("Both classes are required after filtering.")
    audit = {"input_rows": len(df), "invalid_smiles": invalid,
             "conflicting_canonical_smiles": len(bad),
             "unique_molecules": len(clean), "unique_scaffolds": clean.scaffold.nunique()}
    return clean, audit


def evaluate(data: pd.DataFrame, seed: int, split: str):
    indices = np.arange(len(data))
    if split == "random":
        train, test = train_test_split(indices, test_size=.2, random_state=seed,
                                       stratify=data.label)
    else:
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2,
                                            random_state=seed).split(data, groups=data.scaffold))
        assert not set(data.scaffold.iloc[train]) & set(data.scaffold.iloc[test])
    y = data.label.to_numpy()
    if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
        return {"split": split, "seed": seed, "status": "both classes not present"}
    x = np.stack(data.fp)
    model = LogisticRegression(max_iter=1000, random_state=seed)
    model.fit(x[train], y[train])
    p = model.predict_proba(x[test])[:, 1]
    return {"split": split, "seed": seed, "status": "ok",
            "n_train": len(train), "n_test": len(test),
            "test_prevalence": float(y[test].mean()),
            "scaffold_overlap": len(set(data.scaffold.iloc[train]) & set(data.scaffold.iloc[test])),
            "auroc": float(roc_auc_score(y[test], p)),
            "auprc": float(average_precision_score(y[test], p)),
            "brier": float(brier_score_loss(y[test], p))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--output", type=Path, default=Path("herg_pilot"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    data, audit = prepare(pd.read_csv(args.input))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2))
    results = [evaluate(data, seed, method) for seed in args.seeds
               for method in ("random", "scaffold")]
    pd.DataFrame(results).to_csv(args.output / "metrics.csv", index=False)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
