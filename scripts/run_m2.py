"""M2: train and evaluate every model on every split, tuning only on validation partitions.

Usage: python scripts/run_m2.py --config configs/m2_models.yaml [--subsample N]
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

from hergbench.evaluate import choose_threshold, classification_metrics
from hergbench.features import descriptors, morgan_fps
from hergbench.models import model_space, predict_scores


def load_config(path):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cfg["paths"] = {k: os.path.expandvars(v) for k, v in cfg["paths"].items()}
    return cfg


def build_features(data: pd.DataFrame, cfg, cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    key = f"fp_r{cfg['fingerprint']['radius']}_{cfg['fingerprint']['n_bits']}_{len(data)}.npy"
    if (cache / key).exists():
        fp = np.load(cache / key)
    else:
        fp, _ = morgan_fps(data["smiles"], **cfg["fingerprint"])
        np.save(cache / key, fp)
    dkey = f"desc_{len(data)}.csv"
    if (cache / dkey).exists():
        desc = pd.read_csv(cache / dkey)
    else:
        desc = descriptors(data["smiles"])
        desc.to_csv(cache / dkey, index=False)
    return {"fp": fp.astype(np.float32), "desc": desc.to_numpy(dtype=np.float64)}


def fit_one(name: str, spec: dict, X, y, idx: dict, cfg, seed: int) -> tuple[dict, np.ndarray]:
    """Tune on validation, refit on train, score test. Returns (row, test scores)."""
    tr, va, te = idx["train"], idx["valid"], idx["test"]
    best = None
    for params in spec["grid"]:
        est = spec["build"](params).fit(X[tr], y[tr])
        pv = predict_scores(est, X[va])
        score = classification_metrics(y[va], pv, 0.5)[cfg["selection_metric"]]
        if best is None or score > best["valid_score"]:
            best = {"params": params, "valid_score": float(score), "est": est, "pv": pv}
    thr = choose_threshold(y[va], best["pv"], cfg["threshold_objective"])
    pt = predict_scores(best["est"], X[te])
    row = {"model": name, "params": json.dumps(best["params"]),
           "valid_" + cfg["selection_metric"]: round(best["valid_score"], 4),
           **classification_metrics(y[te], pt, thr)}
    return row, pt


def main(config: str, subsample: int | None):
    t0 = time.time()
    cfg = load_config(config)
    res = Path(cfg["paths"]["results_dir"] + ("_smoke" if subsample else ""))
    res.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(cfg["paths"]["splits_file"])
    if subsample:
        data = data.sample(n=subsample, random_state=0).reset_index(drop=True)
    feats = build_features(data, cfg, Path(cfg["paths"]["cache_dir"]))
    y = data["label"].to_numpy()
    space = model_space(seed=0)

    split_cols = [f"{t}_s{s}" for t in cfg["split_types"] for s in cfg["seeds"]]
    split_cols += [c for c in cfg.get("extra_splits", []) if c in data.columns]

    rows, scores = [], {}
    for col in split_cols:
        sp = data[col].to_numpy(dtype=object)
        idx = {p: np.where(sp == p)[0] for p in ("train", "valid", "test")}
        for name in cfg["models"]:
            spec = space[name]
            X = feats[spec["features"]]
            r, pt = fit_one(name, spec, X, y, idx, cfg, seed=0)
            r["split"] = col
            r["split_type"] = col.rsplit("_s", 1)[0] if col[-1].isdigit() else col
            r["seed"] = int(col.rsplit("_s", 1)[1]) if col[-1].isdigit() else -1
            rows.append(r)
            scores[(col, name)] = pt
            print(f"[m2] {col:24s} {name:12s} AUROC={r['auroc']:.3f} AUPRC={r['auprc']:.3f} "
                  f"BA={r['balanced_accuracy']:.3f}", flush=True)

    per_run = pd.DataFrame(rows)
    cols = ["split_type", "split", "seed", "model", "params", "n", "prevalence", "threshold",
            "auroc", "auprc", "brier", "sensitivity", "specificity", "balanced_accuracy", "mcc",
            "tp", "tn", "fp", "fn"]
    per_run[[c for c in cols if c in per_run.columns]].round(4).to_csv(res / "per_run_metrics.csv", index=False)

    metrics = ["auroc", "auprc", "brier", "balanced_accuracy", "sensitivity", "specificity"]
    seeded = per_run[per_run["seed"] >= 0]
    summary = (seeded.groupby(["split_type", "model"])[metrics]
               .agg(["mean", "std"]).round(4))
    summary.to_csv(res / "summary_by_split_type.csv")

    # headline: how much does each split type inflate the score relative to the leak-free one?
    pivot = seeded.pivot_table(index="model", columns="split_type", values="auroc", aggfunc="mean")
    gaps = pd.DataFrame({
        "auroc_group": pivot.get("group"),
        "auroc_random": pivot.get("random"),
        "auroc_scaffoldonly": pivot.get("scaffoldonly"),
    })
    gaps["random_minus_group"] = gaps["auroc_random"] - gaps["auroc_group"]
    gaps["scaffoldonly_minus_group"] = gaps["auroc_scaffoldonly"] - gaps["auroc_group"]
    gaps.round(4).to_csv(res / "optimism_by_model.csv")

    # figure: AUROC per model and split type, with seed spread
    fig, ax = plt.subplots(figsize=(9, 4.5))
    models = [m for m in cfg["models"] if m in set(seeded["model"])]
    types = cfg["split_types"]
    w = 0.8 / len(types)
    for k, t in enumerate(types):
        means = [seeded[(seeded.model == m) & (seeded.split_type == t)]["auroc"].mean() for m in models]
        sds = [seeded[(seeded.model == m) & (seeded.split_type == t)]["auroc"].std() for m in models]
        ax.bar(np.arange(len(models)) + k * w, means, width=w, yerr=sds, capsize=3, label=t)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xticks(np.arange(len(models)) + w, models, fontsize=8)
    ax.set_ylabel("test AUROC (mean +/- sd over 5 seeds)")
    ax.set_ylim(0.4, 1.0)
    ax.set_title("Random splits flatter every model; scaffold-only splits sit in between")
    ax.legend(fontsize=8, title="split")
    fig.tight_layout()
    fig.savefig(res / "auroc_by_split_type.png", dpi=110)
    plt.close(fig)

    np.savez_compressed(res / "test_scores.npz",
                        **{f"{c}|{m}": v for (c, m), v in scores.items()})
    out = {
        "n_molecules": int(len(data)),
        "splits_evaluated": split_cols,
        "models": cfg["models"],
        "selection_metric": cfg["selection_metric"],
        "threshold_objective": cfg["threshold_objective"],
        "summary_by_split_type": json.loads(summary.to_json(orient="index")),
        "optimism_by_model_auroc": json.loads(gaps.round(4).to_json(orient="index")),
        "environment": {"python": platform.python_version(),
                        **{p: version(p) for p in ["scikit-learn", "rdkit", "numpy"]}},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (res / "m2_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(summary.to_string())
    print(gaps.round(4).to_string())
    print("runtime", out["runtime_seconds"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m2_models.yaml")
    ap.add_argument("--subsample", type=int, default=None)
    a = ap.parse_args()
    main(a.config, a.subsample)
