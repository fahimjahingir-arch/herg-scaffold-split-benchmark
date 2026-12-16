"""The QM pilot as a library: cohort selection, per-molecule work, and determinism checking.

Separated from the script so that three things are testable without running any chemistry:
the cohort rule (deterministic and label-blind), the per-molecule unit of work (one process,
one molecule, one thread), and the repeat-determinism comparison - which is the pilot
acceptance criterion that a script-only implementation leaves unverifiable.

Parallelism is over **molecules**, with each xTB process pinned to one thread. That keeps the
per-calculation timings meaningful (they are what the full-run projection is built from) and
avoids oversubscribing the machine with nested OpenMP pools.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

from . import conformers as C
from . import qm, qm_features as QF

RDLogger.DisableLog("rdApp.*")

#: Descriptor columns compared when checking that a repeat run reproduces the first one.
DETERMINISM_COLUMNS = tuple(n + s for n in QF.SINGLE_FEATURES
                            for s in ("_mean", "_sd", "_range"))


@dataclass(frozen=True)
class MoleculeJob:
    """Everything one worker needs; deliberately picklable and free of open handles."""

    mol_id: str
    smiles: str
    charge: int
    n_heavy: int
    n_conformers: int
    n_conformers_qm: int
    conformer_seed: int
    xtb_executable: str
    scratch_dir: str
    method: str = "gfn2"
    solvent: str | None = None
    timeout: int = 600
    threads: int = 1
    xtb_version: str | None = None


def molecule_properties(smiles: str) -> dict:
    """Size, flexibility and formal charge. No label is read anywhere in this module."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"n_heavy": math.nan, "n_rot": math.nan, "charge": math.nan, "mw": math.nan}
    return {"n_heavy": float(mol.GetNumHeavyAtoms()),
            "n_rot": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "charge": float(Chem.GetFormalCharge(mol)),
            "mw": float(Descriptors.MolWt(mol))}


def select_cohort(splits: pd.DataFrame, n: int, *, split_col: str, strata: int = 5,
                  id_col: str = "mol_id") -> pd.DataFrame:
    """Deterministic, label-blind cohort from the TRAIN partition only.

    Rules that protect the frozen evaluation and the later benchmark:

    * **train only** - touching validation or test molecules would contaminate partitions that
      have already been frozen for the primary comparison;
    * **label-blind** - the label column is never read, so molecules cannot be selected for
      being easy, hard, or the errors of an existing model;
    * **deterministic** - no random draw at all. Within each size stratum molecules are sorted
      by rotatable-bond count and taken at evenly spaced ranks, so the same cohort comes back
      on any machine, and a larger ``n`` is close to a superset of a smaller one.
    """
    train = splits[splits[split_col] == "train"].copy()
    props = pd.DataFrame([molecule_properties(s) for s in train["smiles"]], index=train.index)
    train = train.join(props).dropna(subset=["n_heavy"])
    train = train.sort_values(id_col)

    train["size_stratum"] = pd.qcut(train["n_heavy"], strata, labels=False, duplicates="drop")
    n_strata = max(int(train["size_stratum"].nunique()), 1)
    per = max(n // n_strata, 1)
    picks = []
    for _, grp in train.groupby("size_stratum", sort=True):
        by_flex = grp.sort_values(["n_rot", id_col])
        take = min(per, len(by_flex))
        idx = np.unique(np.linspace(0, len(by_flex) - 1, take).round().astype(int))
        picks.append(by_flex.iloc[idx])
    out = pd.concat(picks).drop_duplicates(subset=["smiles"]).sort_values(id_col)
    if len(out) > n:
        # Trim evenly across strata rather than from one end, so the size span is preserved.
        keep = np.unique(np.linspace(0, len(out) - 1, n).round().astype(int))
        out = out.iloc[keep]
    return out.reset_index(drop=True)


def run_one(job: MoleculeJob) -> dict:
    """Conformers then xTB for one molecule. Returns records; never raises on chemistry."""
    cs = C.generate(job.mol_id, job.smiles, n_conformers=job.n_conformers,
                    seed=job.conformer_seed)
    out = {"conformers": cs.as_record(), "qm": [], "features": None}
    if cs.n_kept == 0:
        out["qm"] = [qm.XtbResult(mol_id=job.mol_id, status="embed_failed",
                                  charge=job.charge).as_record()]
        return out
    order = list(np.argsort(cs.energies_kcal)) if cs.energies_kcal else list(range(cs.n_kept))
    results = []
    for rank, cid in enumerate(order[: job.n_conformers_qm]):
        res = qm.run_xtb(C.to_xyz(cs, int(cid)), mol_id=f"{job.mol_id}_c{rank}",
                         work_dir=Path(job.scratch_dir) / job.mol_id,
                         executable=job.xtb_executable, charge=job.charge, uhf=0,
                         method=job.method, solvent=job.solvent, timeout=job.timeout,
                         threads=job.threads, version=job.xtb_version)
        res.conf_index = rank
        results.append(res)
    out["qm"] = [r.as_record() for r in results]
    out["features"] = {"mol_id": job.mol_id,
                       **QF.ensemble_features(results, n_heavy_atoms=job.n_heavy)}
    return out


def run_jobs(jobs: list[MoleculeJob], *, workers: int = 1) -> list[dict]:
    """Run molecule jobs, optionally in a bounded process pool.

    ``workers=1`` runs in-process, which is what the timing measurements use: a pool's
    per-calculation wall clock includes scheduling noise that would distort the projection.
    """
    if workers <= 1:
        return [run_one(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_one, jobs))


def compare_runs(first: pd.DataFrame, second: pd.DataFrame, *,
                 columns=DETERMINISM_COLUMNS, tol: float = 1e-8,
                 id_col: str = "mol_id") -> dict:
    """Compare two feature tables molecule by molecule - the repeat-determinism criterion.

    Tolerance is near-zero on purpose. These are the same geometries fed to the same binary,
    so the honest expectation is bit-identical output; a tolerance wide enough to hide a
    different conformer would make the check meaningless. Any molecule present in one run and
    not the other is a failure, not a skipped row.
    """
    a = first.set_index(id_col)
    b = second.set_index(id_col)
    only_first = sorted(set(a.index) - set(b.index))
    only_second = sorted(set(b.index) - set(a.index))
    shared = [i for i in a.index if i in b.index]
    cols = [c for c in columns if c in a.columns and c in b.columns]

    worst_by_column, mismatches = {}, []
    for c in cols:
        left, right = a.loc[shared, c], b.loc[shared, c]
        both_nan = left.isna() & right.isna()
        # A value that is NaN in exactly one run is a mismatch. It has to be found explicitly:
        # abs(NaN - x) is NaN, and `NaN > tol` is False, so a plain threshold comparison would
        # report "one run failed on this molecule and the other did not" as agreement.
        one_nan = (left.isna() ^ right.isna())
        d = (left - right).abs()[~(both_nan | one_nan)]
        worst = float(d.max()) if len(d) else 0.0
        worst_by_column[c] = float("inf") if one_nan.any() else worst
        for mol_id in d.index[d > tol]:
            mismatches.append({"mol_id": mol_id, "column": c,
                               "first": float(a.loc[mol_id, c]),
                               "second": float(b.loc[mol_id, c]),
                               "abs_diff": float(d.loc[mol_id])})
        for mol_id in one_nan.index[one_nan]:
            mismatches.append({"mol_id": mol_id, "column": c,
                               "first": float(left.loc[mol_id]),
                               "second": float(right.loc[mol_id]),
                               "abs_diff": float("nan"),
                               "note": "missing in exactly one run"})
    finite = [v for v in worst_by_column.values() if v != float("inf")]
    worst = max(finite) if finite else 0.0
    return {"n_compared": len(shared), "n_columns": len(cols), "tolerance": tol,
            "max_abs_difference": worst,
            "deterministic": bool(not mismatches and not only_first and not only_second),
            "n_mismatched_cells": len(mismatches),
            "only_in_first": only_first, "only_in_second": only_second,
            "worst_by_column": dict(sorted(worst_by_column.items(),
                                           key=lambda kv: -kv[1])[:5]),
            "mismatches": mismatches[:20]}


def select_subset_groups(splits: pd.DataFrame, n_target: int, *, split_col: str,
                         group_col: str = "group", id_col: str = "mol_id",
                         parts=("train", "valid", "test")) -> pd.DataFrame:
    """Freeze a subset of the benchmark by taking **whole groups**, label-blind.

    The subset exists because computing descriptors for all 13,136 molecules costs ~28
    core-hours. Three properties are non-negotiable if the subset is to answer the same
    question as the full set:

    * **whole groups only** - splitting a group across the subset boundary would put
      near-duplicate chemistry inside and outside the cohort, which is the leak the group key
      exists to prevent;
    * **the original partition labels are preserved**, never recomputed. Re-splitting the
      subset would create a different benchmark and quietly discard the frozen split;
    * **deterministic and label-blind** - groups are ordered by a stable hash of the group id,
      not by id order (which can track dataset provenance) and not by any property of the
      labels. The same subset comes back on any machine.

    Partition proportions are matched to the target by filling each partition's quota in hash
    order, so the subset keeps roughly the split's own train/valid/test balance.
    """
    import hashlib

    df = splits[splits[split_col].isin(parts)].copy()
    shares = df[split_col].value_counts(normalize=True)

    def order_key(g: str) -> str:
        return hashlib.sha256(str(g).encode()).hexdigest()

    keep_groups: list = []
    for part in parts:
        quota = int(round(n_target * float(shares.get(part, 0.0))))
        sub = df[df[split_col] == part]
        sizes = sub.groupby(group_col).size()
        ordered = sorted(sizes.index, key=order_key)
        taken = 0
        for g in ordered:
            if taken >= quota:
                break
            keep_groups.append(g)
            taken += int(sizes[g])
    out = df[df[group_col].isin(keep_groups)].copy()
    props = pd.DataFrame([molecule_properties(s) for s in out["smiles"]], index=out.index)
    return out.join(props).sort_values(id_col).reset_index(drop=True)
