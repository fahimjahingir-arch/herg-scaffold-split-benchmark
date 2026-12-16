"""M6: QM feasibility pilot - coverage, cost and determinism. No labels, no model.

    python scripts/run_m6_pilot.py --config configs/m6_pilot.yaml
    python scripts/run_m6_pilot.py --config configs/m6_expansion.yaml --repeat 10

``--repeat N`` runs the first N molecules of the cohort a second time, in fresh working
directories, and compares the descriptor tables. That is the pilot's repeat-determinism
acceptance criterion; it is a flag rather than a separate script so it cannot drift from the
code path it is meant to check.

This is engineering feasibility, not evidence about the research question: molecules are
selected label-blind from training partitions only, nothing is fitted, and the outputs are
coverage, failure strata and timing.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from hergbench import pilot as P
from hergbench import qm, qm_features as QF


def build_jobs(cohort: pd.DataFrame, cfg: dict, scratch: Path, version: str | None):
    return [P.MoleculeJob(mol_id=r.mol_id, smiles=r.smiles, charge=int(r.charge),
                          n_heavy=int(r.n_heavy), n_conformers=int(cfg["n_conformers"]),
                          n_conformers_qm=int(cfg["n_conformers_qm"]),
                          conformer_seed=int(cfg.get("conformer_seed", 0xC0FFEE)),
                          xtb_executable=cfg["xtb_executable"], scratch_dir=str(scratch),
                          method=cfg.get("method", "gfn2"), solvent=cfg.get("solvent"),
                          timeout=int(cfg.get("timeout", 600)),
                          threads=int(cfg.get("threads", 1)), xtb_version=version)
            for r in cohort.itertuples()]


def collect(outputs):
    conf = pd.DataFrame([o["conformers"] for o in outputs])
    qm_df = pd.DataFrame([rec for o in outputs for rec in o["qm"]])
    feats = pd.DataFrame([o["features"] for o in outputs if o["features"] is not None])
    return conf, qm_df, feats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m6_pilot.yaml", type=Path)
    ap.add_argument("--repeat", type=int, default=0,
                    help="re-run the first N molecules in fresh directories and compare")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(cfg["scratch_dir"])
    workers = int(cfg.get("workers", 1))

    splits = pd.read_csv(cfg["splits_csv"])
    if "mol_id" not in splits.columns:
        splits = splits.reset_index().rename(columns={"index": "i"})
        splits["mol_id"] = splits["i"].map(lambda i: f"M{i:05d}")
    if cfg.get("cohort_csv"):
        # A frozen cohort selected elsewhere (the M7 subset): used as-is, never re-sampled.
        cohort = pd.read_csv(cfg["cohort_csv"])
    else:
        cohort = P.select_cohort(splits, int(cfg["n_molecules"]), split_col=cfg["split_col"])
    keep = [c for c in ("mol_id", "smiles", "n_heavy", "n_rot", "charge", "mw")
            if c in cohort.columns]
    cohort[keep].to_csv(out_dir / "cohort.csv", index=False)

    version = qm.tool_version(cfg["xtb_executable"])
    jobs = build_jobs(cohort, cfg, scratch, version)
    started = time.time()
    outputs = P.run_jobs(jobs, workers=workers)
    elapsed = time.time() - started
    conf, qm_df, feats = collect(outputs)
    conf.to_csv(out_dir / "conformer_records.csv", index=False)
    qm_df.to_csv(out_dir / "qm_records.csv", index=False)
    feats.to_csv(out_dir / "qm_features.csv", index=False)

    determinism = None
    if args.repeat > 0:
        repeat_scratch = scratch.parent / (scratch.name + "_repeat")
        shutil.rmtree(repeat_scratch, ignore_errors=True)
        rep_jobs = [P.MoleculeJob(**{**j.__dict__, "scratch_dir": str(repeat_scratch)})
                    for j in jobs[: args.repeat]]
        rep_started = time.time()
        rep_out = P.run_jobs(rep_jobs, workers=workers)
        _, rep_qm, rep_feats = collect(rep_out)
        # Compare like with like: the repeat covers only the first N molecules, so the full
        # table is restricted to those ids. compare_runs treats a molecule present in one
        # table and not the other as a failure - correct as a contract, wrong if the caller
        # hands it a subset and a superset.
        repeated_ids = set(rep_feats["mol_id"])
        determinism = P.compare_runs(feats[feats["mol_id"].isin(repeated_ids)], rep_feats)
        determinism["n_molecules_repeated"] = len(rep_jobs)
        determinism["seconds"] = round(time.time() - rep_started, 1)
        rep_feats.to_csv(out_dir / "qm_features_repeat.csv", index=False)
        pd.DataFrame(determinism["mismatches"]).to_csv(out_dir / "determinism_mismatches.csv",
                                                       index=False)

    ok = qm_df[qm_df["status"] == "ok"]
    secs = ok["seconds"].dropna()
    xtb_total = float(qm_df["seconds"].fillna(0).sum())
    n_mols = len(cohort)
    per_mol_other = (elapsed * max(workers, 1) - xtb_total) / n_mols if n_mols else 0.0
    summary = {
        "milestone": f"M6 {out_dir.name} (feasibility only; no label read, no model fitted)",
        "cohort": {"n_molecules": n_mols, "split_col": cfg["split_col"], "partition": "train",
                   "selection": "deterministic, label-blind, size-stratified",
                   "heavy_atoms": {"min": float(cohort["n_heavy"].min()),
                                   "median": float(cohort["n_heavy"].median()),
                                   "max": float(cohort["n_heavy"].max())},
                   "rotatable_bonds_median": float(cohort["n_rot"].median()),
                   "n_charged": int((cohort["charge"] != 0).sum())},
        "xtb": {"version": version, "method": cfg.get("method", "gfn2"),
                "solvent": cfg.get("solvent"), "threads_per_calculation": int(cfg.get("threads", 1)),
                "workers": workers, "conformers_per_molecule": int(cfg["n_conformers_qm"])},
        "coverage": {"n_calculations": int(len(qm_df)),
                     "n_ok": int(len(ok)),
                     "coverage": float(len(ok) / len(qm_df)) if len(qm_df) else 0.0,
                     "by_status": qm_df["status"].value_counts().to_dict(),
                     "molecules_with_no_usable_calculation":
                         int(n_mols - qm_df[qm_df.status == "ok"]["mol_id"]
                             .str.rsplit("_c", n=1).str[0].nunique())},
        "conformers": {"generated": int(conf["n_kept"].sum()),
                       "force_fields": conf["force_field"].value_counts().to_dict(),
                       "uff_fallbacks": int(conf["used_fallback"].sum()),
                       "embed_failures": int((conf["n_kept"] == 0).sum())},
        "timing_seconds": {
            "xtb_median": float(secs.median()) if len(secs) else None,
            "xtb_p90": float(secs.quantile(0.9)) if len(secs) else None,
            "xtb_max": float(secs.max()) if len(secs) else None,
            "xtb_total": round(xtb_total, 1),
            "wall_total": round(elapsed, 1),
            "core_seconds_total": round(elapsed * max(workers, 1), 1),
            "non_xtb_per_molecule": round(per_mol_other, 2)},
        "projection_full_dataset": {
            "n_molecules": int(len(splits)),
            "calculations": int(len(splits)) * int(cfg["n_conformers_qm"]),
            "xtb_core_hours": round(xtb_total / n_mols * len(splits) / 3600, 2),
            "conformer_core_hours": round(per_mol_other * len(splits) / 3600, 1),
            "total_core_hours": round((xtb_total / n_mols + per_mol_other) * len(splits) / 3600, 1)},
        "determinism": determinism,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "rdkit": __import__("rdkit").__version__},
    }
    (out_dir / "m6_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                             encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("coverage", "timing_seconds",
                                              "projection_full_dataset", "determinism")},
                     indent=2, default=str))


if __name__ == "__main__":
    main()
