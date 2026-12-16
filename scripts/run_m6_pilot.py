"""M6: QM feasibility pilot - can we compute xTB descriptors here, at what cost and coverage?

    python scripts/run_m6_pilot.py --config configs/m6_pilot.yaml

This is an **engineering feasibility** run, not evidence about the research question. It
produces no model, fits nothing and touches no label: molecules are selected label-blind from
training partitions only, by a deterministic rule, and the outputs are coverage, failure
strata and timing.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from hergbench import conformers as C
from hergbench import qm, qm_features as QF

RDLogger.DisableLog("rdApp.*")


def select_molecules(splits: pd.DataFrame, n: int, *, split_col: str, seed: int,
                     strata: int = 5) -> pd.DataFrame:
    """Deterministic, label-blind selection spanning size, flexibility and charge.

    Rules that matter for the later benchmark's integrity:

    * **training partitions only** - a pilot that touched validation or test molecules would
      contaminate the frozen evaluation before it is run;
    * **label-blind** - the label column is never read here, so molecules cannot be chosen
      for being easy or for being errors of an existing model;
    * **deterministic** - sorted by molecule id within strata, with a fixed seed, so the same
      cohort comes back on a rerun and the molecule ids stay stable.
    """
    train = splits[splits[split_col] == "train"].copy()
    props = []
    for smi in train["smiles"]:
        mol = Chem.MolFromSmiles(smi)
        props.append((mol.GetNumHeavyAtoms(), rdMolDescriptors.CalcNumRotatableBonds(mol),
                      Chem.GetFormalCharge(mol), Descriptors.MolWt(mol)) if mol
                     else (np.nan,) * 4)
    train[["n_heavy", "n_rot", "charge", "mw"]] = pd.DataFrame(props, index=train.index)
    train = train.dropna(subset=["n_heavy"])

    # Size strata, then within each stratum alternate low/high flexibility, so the cohort is
    # not accidentally all rigid aromatics.
    train["size_stratum"] = pd.qcut(train["n_heavy"], strata, labels=False, duplicates="drop")
    rng = np.random.default_rng(seed)
    picks = []
    per = max(n // max(train["size_stratum"].nunique(), 1), 1)
    for _, grp in train.groupby("size_stratum", sort=True):
        grp = grp.sort_values(["mol_id"] if "mol_id" in grp else ["smiles"])
        by_flex = grp.sort_values("n_rot")
        take = min(per, len(grp))
        idx = np.linspace(0, len(by_flex) - 1, take).round().astype(int)
        picks.append(by_flex.iloc[idx])
    out = pd.concat(picks).drop_duplicates(subset=["smiles"]).head(n)
    # Deliberately include any charged molecules present, since charge handling is the thing
    # most likely to break and the least likely to be sampled by chance.
    charged = train[train["charge"] != 0]
    if len(charged) and (out["charge"] != 0).sum() == 0:
        out = pd.concat([out.iloc[:-1], charged.sort_values("mol_id").head(1)])
    return out.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m6_pilot.yaml", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"])
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    scratch = Path(cfg["scratch_dir"])

    splits = pd.read_csv(cfg["splits_csv"])
    if "mol_id" not in splits.columns:
        splits = splits.reset_index().rename(columns={"index": "mol_id"})
        splits["mol_id"] = splits["mol_id"].map(lambda i: f"M{i:05d}")
    cohort = select_molecules(splits, int(cfg["n_molecules"]), split_col=cfg["split_col"],
                              seed=int(cfg.get("seed", 0)))
    cohort[["mol_id", "smiles", "n_heavy", "n_rot", "charge", "mw"]].to_csv(
        out_dir / "cohort.csv", index=False)

    version = qm.tool_version(cfg["xtb_executable"])
    started = time.time()
    conf_records, qm_records, feature_rows = [], [], []
    for row in cohort.itertuples():
        cs = C.generate(row.mol_id, row.smiles, n_conformers=int(cfg["n_conformers"]),
                        seed=int(cfg.get("conformer_seed", 0xC0FFEE)))
        conf_records.append(cs.as_record())
        if cs.n_kept == 0:
            qm_records.append(qm.XtbResult(mol_id=row.mol_id, status="embed_failed",
                                           charge=int(row.charge)))
            continue
        results = []
        order = np.argsort(cs.energies_kcal) if cs.energies_kcal else range(cs.n_kept)
        for rank, cid in enumerate(list(order)[: int(cfg["n_conformers_qm"])]):
            res = qm.run_xtb(C.to_xyz(cs, int(cid)), mol_id=f"{row.mol_id}_c{rank}",
                             work_dir=scratch / row.mol_id, executable=cfg["xtb_executable"],
                             charge=int(row.charge), uhf=0, method=cfg.get("method", "gfn2"),
                             solvent=cfg.get("solvent"), timeout=int(cfg.get("timeout", 600)),
                             threads=int(cfg.get("threads", 1)), version=version)
            res.conf_index = rank
            results.append(res)
            qm_records.append(res)
        feats = QF.ensemble_features(results, n_heavy_atoms=int(row.n_heavy))
        feature_rows.append({"mol_id": row.mol_id, **feats})

    elapsed = time.time() - started
    pd.DataFrame(conf_records).to_csv(out_dir / "conformer_records.csv", index=False)
    qm_df = pd.DataFrame([r.as_record() for r in qm_records])
    qm_df.to_csv(out_dir / "qm_records.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(out_dir / "qm_features.csv", index=False)

    ok = qm_df[qm_df["status"] == "ok"]
    secs = ok["seconds"].dropna()
    coverage = QF.coverage_table(qm_records)
    n_mols = len(cohort)
    summary = {
        "milestone": "M6 pilot (feasibility only, no model fitted, no label used)",
        "cohort": {"n_molecules": n_mols, "split_col": cfg["split_col"],
                   "partition": "train", "selection": "deterministic, label-blind",
                   "heavy_atoms": {"min": float(cohort["n_heavy"].min()),
                                   "median": float(cohort["n_heavy"].median()),
                                   "max": float(cohort["n_heavy"].max())},
                   "n_charged": int((cohort["charge"] != 0).sum())},
        "xtb": {"version": version, "method": cfg.get("method", "gfn2"),
                "solvent": cfg.get("solvent"), "threads": int(cfg.get("threads", 1)),
                "conformers_per_molecule": int(cfg["n_conformers_qm"])},
        "coverage": coverage,
        "timing_seconds_per_calculation": {
            "median": float(secs.median()) if len(secs) else None,
            "p90": float(secs.quantile(0.9)) if len(secs) else None,
            "max": float(secs.max()) if len(secs) else None,
            "total_wall": round(elapsed, 1)},
        "projection_full_dataset": {
            "n_molecules": int(len(splits)),
            "calculations": int(len(splits)) * int(cfg["n_conformers_qm"]),
            "core_hours_at_median": (round(float(secs.median()) * len(splits)
                                           * int(cfg["n_conformers_qm"]) / 3600, 1)
                                     if len(secs) else None)},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "rdkit": __import__("rdkit").__version__},
    }
    (out_dir / "m6_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("coverage", "timing_seconds_per_calculation",
                                              "projection_full_dataset")}, indent=2))


if __name__ == "__main__":
    main()
