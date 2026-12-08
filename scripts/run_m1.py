"""M1: download -> curate -> scaffolds/descriptors -> versioned splits -> split audit.

Usage: python scripts/run_m1.py --config configs/m1_data.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from hergbench.curate import curate
from hergbench.data import HERG_KARIM, fetch, load_raw
from hergbench.features import (ACYCLIC, descriptors, flat_smiles, max_tanimoto_to_reference,
                                morgan_fps, scaffold)
from hergbench.splits import (check_split, merge_keys, random_split, scaffold_split,
                              scaffold_split_largest_first)


def load_config(path):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cfg["paths"] = {k: os.path.expandvars(v) for k, v in cfg["paths"].items()}
    return cfg


def main(config: str):
    t0 = time.time()
    cfg = load_config(config)
    res = Path(cfg["paths"]["results_dir"])
    res.mkdir(parents=True, exist_ok=True)
    frac = tuple(cfg["split_fractions"])

    raw_path = fetch(cfg["paths"]["raw_dir"])
    raw = load_raw(raw_path)
    clean, audit = curate(raw)
    clean["scaffold"] = clean["smiles"].map(scaffold)
    clean["generic_scaffold"] = clean["smiles"].map(lambda s: scaffold(s, generic=True))
    clean["flat_smiles"] = clean["smiles"].map(flat_smiles)
    # primary grouping key: scaffold OR stereoisomer, transitively. Scaffold alone leaks, because
    # Bemis-Murcko keeps stereochemistry while ECFP ignores it (see M1 findings).
    clean["group"] = merge_keys(clean["scaffold"], clean["flat_smiles"])

    sizes = clean["scaffold"].value_counts()
    audit["scaffolds"] = {
        "n_unique": int(len(sizes)),
        "n_acyclic_molecules": int((clean["scaffold"] == ACYCLIC).sum()),
        "frac_molecules_in_singleton_scaffolds": float((clean["scaffold"].map(sizes) == 1).mean()),
        "largest_group": {"scaffold": str(sizes.index[0]), "n": int(sizes.iloc[0])},
        "n_unique_generic": int(clean["generic_scaffold"].nunique()),
        "label_purity_weighted": float(clean.groupby("scaffold")["label"]
                                       .agg(lambda s: max(s.mean(), 1 - s.mean()) * len(s)).sum() / len(clean)),
    }
    gsizes = clean["group"].value_counts()
    audit["groups"] = {
        "key": "transitive closure of Bemis-Murcko scaffold and flat (stereo-free) SMILES",
        "n_unique_flat_smiles": int(clean["flat_smiles"].nunique()),
        "n_stereo_pairs_merged": int(len(clean) - clean["flat_smiles"].nunique()),
        "n_unique_groups": int(len(gsizes)),
        "n_scaffold_groups_absorbed": int(audit["scaffolds"]["n_unique"] - len(gsizes)),
        "largest_group_n": int(gsizes.iloc[0]),
        "frac_molecules_in_singleton_groups": float((clean["group"].map(gsizes) == 1).mean()),
    }
    desc = descriptors(clean["smiles"])
    desc["label"] = clean["label"].values
    desc.groupby("label").median().round(3).to_csv(res / "descriptor_medians_by_label.csv")

    # versioned splits. `group_*` is the primary scaffold-disjoint split (stereo-aware);
    # `scaffoldonly_*` keeps the naive scaffold-only key as a labelled sensitivity analysis.
    splits = clean[["mol_id", "smiles", "label", "scaffold", "flat_smiles", "group"]].copy()
    for s in cfg["seeds"]:
        splits[f"random_s{s}"] = random_split(clean["label"], s, frac)
        splits[f"group_s{s}"] = scaffold_split(clean["group"], s, frac)
        splits[f"scaffoldonly_s{s}"] = scaffold_split(clean["scaffold"], s, frac)
    splits["group_largest_first"] = scaffold_split_largest_first(clean["group"], frac)
    split_cols = [c for c in splits.columns
                  if c.startswith(("random_", "group_s", "scaffoldonly_s", "group_largest"))]
    Path(cfg["paths"]["splits_file"]).parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(cfg["paths"]["splits_file"], index=False)

    # audit each split: sizes, prevalence, scaffold overlap, novelty of test vs train
    _, bvs = morgan_fps(clean["smiles"], **cfg["fingerprint"])
    y = clean["label"].to_numpy()
    rows, nn = [], {}
    for col in split_cols:
        sp = splits[col].to_numpy(dtype=object)
        info = check_split(sp, clean["scaffold"].to_numpy())
        tr, te = np.where(sp == "train")[0], np.where(sp == "test")[0]
        sim = max_tanimoto_to_reference([bvs[i] for i in te], [bvs[i] for i in tr])
        nn[col] = sim
        train_flat = set(clean["flat_smiles"].iloc[tr])
        rows.append({
            "split": col, "type": col.rsplit("_s", 1)[0] if "_s" in col and col[-1].isdigit() else col,
            "n_train": info["train"], "n_valid": info["valid"], "n_test": info["test"],
            "prev_train": float(y[tr].mean()), "prev_test": float(y[te].mean()),
            "test_scaffolds": int(clean["scaffold"].iloc[te].nunique()),
            "scaffold_overlap_train_test": info["group_overlap"]["train-test"],
            # the leakage check: a test molecule a fingerprint model cannot tell from a train one
            "frac_test_identical_to_train_fp": float((sim >= 1.0).mean()),
            "frac_test_stereoisomer_of_train": float(
                clean["flat_smiles"].iloc[te].isin(train_flat).mean()),
            "nn_sim_median": float(np.median(sim)),
            "nn_sim_frac_below_0.4": float((sim < 0.4).mean()),
            "nn_sim_frac_at_least_0.7": float((sim >= 0.7).mean()),
        })
    summ = pd.DataFrame(rows)
    summ.round(4).to_csv(res / "split_audit.csv", index=False)
    audit_cols = ["prev_test", "scaffold_overlap_train_test", "frac_test_identical_to_train_fp",
                  "frac_test_stereoisomer_of_train", "nn_sim_median", "nn_sim_frac_below_0.4",
                  "nn_sim_frac_at_least_0.7"]
    by_type = summ.groupby("type")[audit_cols].agg(["mean", "std"])

    # figures
    fig, ax = plt.subplots(figsize=(7, 4))
    for col, color in [("random_s0", "tab:blue"), ("scaffoldonly_s0", "tab:green"),
                       ("group_s0", "tab:orange"), ("group_largest_first", "tab:red")]:
        ax.hist(nn[col], bins=40, range=(0, 1), histtype="step", lw=1.6, density=True, color=color,
                label=f"{col} (median {np.median(nn[col]):.2f})")
    ax.set_xlabel("max Tanimoto similarity of each test molecule to the training set (ECFP4)")
    ax.set_ylabel("density")
    ax.set_title("How novel is the test set under each split?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "nn_similarity_by_split.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    vc = sizes.clip(upper=30).value_counts().sort_index()
    ax.bar(vc.index, vc.values, width=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("molecules per Bemis-Murcko scaffold (30 = 30+)")
    ax.set_ylabel("number of scaffolds (log)")
    ax.set_title(f"{len(sizes):,} scaffolds for {len(clean):,} molecules")
    fig.tight_layout()
    fig.savefig(res / "scaffold_group_sizes.png", dpi=110)
    plt.close(fig)

    summary = {
        "dataset": {k: v for k, v in HERG_KARIM.items() if k != "filename"},
        "curation_audit": audit,
        "split_audit_by_type": json.loads(by_type.round(4).to_json(orient="index")),
        "splits_file": cfg["paths"]["splits_file"],
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        **{p: version(p) for p in ["rdkit", "numpy", "pandas", "scikit-learn"]}},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (res / "m1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    print(by_type.round(3).to_string())
    print("runtime", summary["runtime_seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m1_data.yaml")
    main(ap.parse_args().config)
