"""M7 on the frozen subset: does adding QM descriptors help under a group-disjoint split?

    python scripts/run_m7_subset.py --config configs/m7_subset.yaml

The primary comparison is `classical+qm` against `classical`, by test AUROC on the frozen
`group_s0` partitions of the 2,407-molecule subset, with the prespecified 0.02 threshold and a
paired cluster bootstrap over evaluation groups. Everything else in the output is exploratory
and is labelled as such.

Model selection uses the validation partition only. The test partition is scored once per
(block, model) and never used to choose anything.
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hergbench import benchmark as B
from hergbench import features as F

#: Equal tuning budget per model family, so no block can win by being searched harder.
GRIDS = {
    "logreg": [{"C": c} for c in (0.03, 0.1, 1.0, 10.0)],
    "hgb": [{"max_leaf_nodes": n, "learning_rate": lr}
            for n, lr in ((15, 0.05), (31, 0.1), (15, 0.1), (31, 0.05))],
}


def build(model: str, params: dict, seed: int):
    if model == "logreg":
        return Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(C=params["C"], max_iter=5000,
                                                    random_state=seed))])
    return Pipeline([("scale", StandardScaler()),
                     ("clf", HistGradientBoostingClassifier(
                         max_leaf_nodes=params["max_leaf_nodes"],
                         learning_rate=params["learning_rate"], max_iter=300,
                         early_stopping=True, validation_fraction=0.15,
                         random_state=seed))])


def fit_and_score(df: pd.DataFrame, block: B.Block, model: str, *, part_col: str,
                  seed: int) -> dict:
    """Fit on train, choose hyper-parameters on validation, score test exactly once."""
    tr, va, te = (df[df[part_col] == p] for p in ("train", "valid", "test"))
    cols = list(block.columns)
    Xtr, ytr = tr[cols].to_numpy(float), tr["label"].to_numpy(int)
    Xva, yva = va[cols].to_numpy(float), va["label"].to_numpy(int)
    Xte, yte = te[cols].to_numpy(float), te["label"].to_numpy(int)

    best, best_auc, best_params = None, -np.inf, None
    for params in GRIDS[model]:
        est = build(model, params, seed).fit(Xtr, ytr)
        auc = B.metrics(yva, est.predict_proba(Xva)[:, 1])["auroc"]
        if auc > best_auc:
            best, best_auc, best_params = est, auc, params
    scores = best.predict_proba(Xte)[:, 1]
    return {"block": block.name, "kind": block.kind, "model": model,
            "n_features": block.n_features, "params": best_params,
            "valid_auroc": float(best_auc),
            **{f"test_{k}": v for k, v in B.metrics(yte, scores).items()},
            "_scores": scores, "_y": yte, "_groups": te["group"].to_numpy()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/m7_subset.yaml", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out_dir = Path(cfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    part_col = cfg.get("part_col", "group_s0")
    started = time.time()

    cohort = pd.read_csv(cfg["cohort_csv"])
    qm_feats = pd.read_csv(cfg["qm_features_csv"])
    df = cohort.merge(qm_feats, on="mol_id", how="left")

    # The other frozen split seeds, for the consistency check. Read from the manifest rather
    # than recomputed: these partitions are fixed and are never re-derived here.
    extra_splits = [c for c in cfg.get("consistency_split_cols", [])]
    if extra_splits and cfg.get("splits_csv"):
        man = pd.read_csv(cfg["splits_csv"])
        man = man.reset_index().rename(columns={"index": "i"})
        man["mol_id"] = man["i"].map(lambda i: f"M{i:05d}")
        have = [c for c in extra_splits if c in man.columns]
        if have:
            df = df.merge(man[["mol_id", *have]], on="mol_id", how="left")

    # Classical features: the repository's existing 11 descriptors, plus an equally sized
    # block of EXTRA classical descriptors used only as the dimension control. The extra block
    # is computed here rather than reused from the cohort's bookkeeping columns, which are
    # renamed copies of three classical descriptors and so would make the control a no-op.
    desc = F.descriptors(df["smiles"])
    desc.columns = [f"desc_{c}" for c in desc.columns]
    df = pd.concat([df, desc.set_index(df.index)], axis=1)
    classical = list(desc.columns)

    qm = [c for c in B.qm_columns(df) if df[c].notna().any()]

    extra_frame = F.extra_descriptors(df["smiles"])
    extra_frame.columns = [f"extra_{c}" for c in extra_frame.columns]
    df = pd.concat([df, extra_frame.set_index(df.index)], axis=1)
    extra = list(extra_frame.columns)[: len(qm)]
    B.assert_distinct(df, classical, extra)

    blocks = B.build_blocks(classical, qm, extra, list(B.QM_CONTROL_COLUMNS))

    cov = B.coverage_by_stratum(df, qm)
    cov.to_csv(out_dir / "qm_coverage_by_stratum.csv", index=False)
    matched, audit = B.matched_cohort(df, qm)

    rows, scored = [], {}
    for frame_name, frame in (("full", df), ("matched", matched)):
        for block in blocks:
            if frame_name == "full" and block.kind != "classical":
                continue      # the full-cohort baseline exists to show what matching costs
            for model in cfg.get("models", ["logreg", "hgb"]):
                r = fit_and_score(frame, block, model, part_col=part_col, seed=seed)
                key = (frame_name, block.name, model)
                scored[key] = r
                rows.append({"cohort": frame_name,
                             **{k: v for k, v in r.items() if not k.startswith("_")}})

    # Negative control: QM columns permuted within training rows only.
    shuffled = B.shuffle_within_train(matched, qm, part_col=part_col, seed=seed)
    qm_block = next(b for b in blocks if b.name == "classical+qm")
    for model in cfg.get("models", ["logreg", "hgb"]):
        r = fit_and_score(shuffled, qm_block, model, part_col=part_col, seed=seed)
        r["block"] = "classical+qm_shuffled"
        scored[("matched", "classical+qm_shuffled", model)] = r
        rows.append({"cohort": "matched", **{k: v for k, v in r.items()
                                             if not k.startswith("_")}})

    results = pd.DataFrame(rows)
    results.to_csv(out_dir / "block_results.csv", index=False)

    # Paired comparisons, all on the matched cohort's test partition.
    comparisons = [("classical+qm", "classical", "primary"),
                   ("classical+qm", "classical+extra", "exploratory"),
                   ("classical+qm", "classical+size", "exploratory"),
                   ("classical+qm_shuffled", "classical", "negative control"),
                   ("qm_only", "classical", "exploratory")]
    pair_rows = []
    for model in cfg.get("models", ["logreg", "hgb"]):
        for a, b, status in comparisons:
            ra, rb = scored.get(("matched", a, model)), scored.get(("matched", b, model))
            if ra is None or rb is None:
                continue
            boot = B.paired_group_bootstrap(ra["_y"], ra["_scores"], rb["_scores"],
                                            ra["_groups"], n_boot=int(cfg.get("n_boot", 2000)),
                                            seed=seed)
            pair_rows.append({"model": model, "a": a, "b": b, "status": status,
                              "auroc_a": ra["test_auroc"], "auroc_b": rb["test_auroc"],
                              **boot,
                              "verdict": B.verdict(boot["observed_delta"], boot["ci_low"],
                                                   boot["ci_high"])})
    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(out_dir / "paired_comparisons.csv", index=False)

    # Consistency across the other frozen split seeds, on the SAME subset and the same
    # features. The protocol asks for per-seed deltas as a consistency check rather than as
    # inference: the seeds share molecules, so these are not independent replications, and
    # pooling them would understate the uncertainty. Reported, never aggregated into the
    # headline. Written before any result was seen.
    seed_rows = []
    for col in cfg.get("consistency_split_cols", []):
        if col not in matched.columns:
            continue
        for model in cfg.get("models", ["logreg", "hgb"]):
            try:
                ra = fit_and_score(matched, qm_block, model, part_col=col, seed=seed)
                rb = fit_and_score(matched, next(b for b in blocks if b.name == "classical"),
                                   model, part_col=col, seed=seed)
            except (ValueError, KeyError) as exc:
                seed_rows.append({"split_col": col, "model": model, "status": f"skipped: {exc}"})
                continue
            seed_rows.append({"split_col": col, "model": model, "status": "ok",
                              "n_test": int(ra["test_n"]),
                              "auroc_classical_qm": ra["test_auroc"],
                              "auroc_classical": rb["test_auroc"],
                              "delta": ra["test_auroc"] - rb["test_auroc"]})
    consistency = pd.DataFrame(seed_rows)
    if len(consistency):
        consistency.to_csv(out_dir / "seed_consistency.csv", index=False)

    primary = pairs[(pairs["status"] == "primary")
                    & (pairs["model"] == cfg.get("primary_model", "hgb"))]
    summary = {
        "milestone": "M7 (frozen subset)",
        "primary_question": ("Does adding QM descriptors to classical features improve "
                             "group-disjoint test AUROC by at least 0.02?"),
        "primary_model": cfg.get("primary_model", "hgb"),
        "meaningful_delta": B.MEANINGFUL_DELTA,
        "cohort": {"n_subset": int(len(df)), "n_groups": int(df["group"].nunique()),
                   "partitions": df[part_col].value_counts().to_dict(),
                   "matched_complete_case": audit},
        "n_qm_features": len(qm), "qm_features": qm,
        "n_classical_features": len(classical),
        "primary_result": primary.to_dict("records"),
        "all_comparisons": pairs.to_dict("records"),
        "seed_consistency": consistency.to_dict("records") if len(consistency) else [],
        "blocks": [{"name": b.name, "kind": b.kind, "n_features": b.n_features,
                    "description": b.description} for b in blocks],
        "wall_clock_s": round(time.time() - started, 1),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "rdkit": __import__("rdkit").__version__},
    }
    (out_dir / "m7_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n",
                                             encoding="utf-8")
    print(results.drop(columns=[c for c in results.columns if c.startswith("_")]).to_string(index=False))
    print()
    print(pairs[["model", "a", "b", "status", "observed_delta", "ci_low", "ci_high",
                 "verdict"]].round(4).to_string(index=False))
    if len(consistency):
        print("\nconsistency across the other frozen split seeds (exploratory):")
        print(consistency.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
