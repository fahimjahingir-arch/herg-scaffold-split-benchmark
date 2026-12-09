"""M3: decompose the random-vs-group optimism into novelty, prevalence and residual difficulty.

Re-fits the M2 models with the identical protocol (tune on validation by AUPRC, refit, score
test) because M3 needs two things M2 did not store: the validation scores, for a Platt
recalibration that is fitted off-test, and the nearest-neighbour similarity of every test
molecule to the training set of its own split.

Usage: python scripts/run_m3.py --config configs/m3_analysis.yaml [--subsample N] [--models rf_fp]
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

from hergbench.analysis import (assign_buckets, bucket_names, bucket_shares, calibration_error,
                                calibration_table, fit_platt, matched_metric, metric_by_bucket,
                                unmatched_target_share)
from hergbench.evaluate import choose_threshold, classification_metrics
from hergbench.features import descriptors, max_tanimoto_to_reference, morgan_fps
from hergbench.models import model_space, predict_scores


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cfg["paths"] = {k: os.path.expandvars(v) for k, v in cfg["paths"].items()}
    return cfg


def build_features(data: pd.DataFrame, cfg: dict, cache: Path) -> tuple[dict, list]:
    """Fingerprint matrix and descriptors (cached), plus bit vectors for Tanimoto (not cached)."""
    cache.mkdir(parents=True, exist_ok=True)
    fpc = cfg["fingerprint"]
    key = f"fp_r{fpc['radius']}_{fpc['n_bits']}_{len(data)}.npy"
    fp, bvs = morgan_fps(data["smiles"], **fpc)
    if not (cache / key).exists():
        np.save(cache / key, fp)
    dkey = f"desc_{len(data)}.csv"
    if (cache / dkey).exists():
        desc = pd.read_csv(cache / dkey)
    else:
        desc = descriptors(data["smiles"])
        desc.to_csv(cache / dkey, index=False)
    return {"fp": fp.astype(np.float32), "desc": desc.to_numpy(dtype=np.float64)}, bvs


def nn_similarity(data: pd.DataFrame, bvs: list, split_cols: list, cache: Path) -> dict:
    """For each split, the max Tanimoto from every test molecule to that split's training set."""
    out = {}
    path = cache / f"nn_sim_test_{len(data)}.npz"
    have = dict(np.load(path)) if path.exists() else {}
    for col in split_cols:
        sp = data[col].to_numpy(dtype=object)
        te = np.where(sp == "test")[0]
        if col in have and len(have[col]) == len(te):
            out[col] = have[col]
            continue
        tr = np.where(sp == "train")[0]
        t0 = time.time()
        out[col] = max_tanimoto_to_reference([bvs[i] for i in te], [bvs[i] for i in tr])
        print(f"[m3] nn-sim {col:24s} n_test={len(te)} {time.time() - t0:.1f}s", flush=True)
    np.savez_compressed(path, **out)
    return out


def fit_one(name: str, spec: dict, X, y, idx: dict, cfg: dict):
    """Identical protocol to M2, but the validation scores are returned as well."""
    tr, va, te = idx["train"], idx["valid"], idx["test"]
    best = None
    for params in spec["grid"]:
        est = spec["build"](params).fit(X[tr], y[tr])
        pv = predict_scores(est, X[va])
        score = classification_metrics(y[va], pv, 0.5)[cfg["selection_metric"]]
        if best is None or score > best["valid_score"]:
            best = {"params": params, "valid_score": float(score), "est": est, "pv": pv}
    thr = choose_threshold(y[va], best["pv"], cfg["threshold_objective"])
    return best, thr, predict_scores(best["est"], X[te])


def main(config: str, subsample: int | None, only_models: list | None) -> None:
    t0 = time.time()
    cfg = load_config(config)
    if only_models:
        cfg["models"] = only_models
    res = Path(cfg["paths"]["results_dir"] + ("_smoke" if subsample else ""))
    res.mkdir(parents=True, exist_ok=True)
    edges = tuple(cfg["similarity_edges"])
    names = bucket_names(edges)
    nb = len(names)

    data = pd.read_csv(cfg["paths"]["splits_file"])
    if subsample:
        data = data.sample(n=subsample, random_state=0).reset_index(drop=True)
    cache = Path(cfg["paths"]["cache_dir"])
    feats, bvs = build_features(data, cfg, cache)
    y = data["label"].to_numpy()
    space = model_space(seed=0)

    split_cols = [f"{t}_s{s}" for t in cfg["split_types"] for s in cfg["seeds"]]
    split_cols += [c for c in cfg.get("extra_splits", []) if c in data.columns]
    sim = nn_similarity(data, bvs, split_cols, cache)
    buckets = {c: assign_buckets(sim[c], edges) for c in split_cols}
    assert all((b >= 0).all() for b in buckets.values()), "a similarity fell outside the edges"

    # ---------------------------------------------------------------- per-run fits and metrics
    rows, bucket_rows, test_scores, test_y, test_buckets = [], [], {}, {}, {}
    curves = []
    for col in split_cols:
        sp = data[col].to_numpy(dtype=object)
        idx = {p: np.where(sp == p)[0] for p in ("train", "valid", "test")}
        yt = y[idx["test"]]
        for name in cfg["models"]:
            spec = space[name]
            X = feats[spec["features"]]
            best, thr, pt = fit_one(name, spec, X, y, idx, cfg)
            cal = fit_platt(y[idx["valid"]], best["pv"])
            pt_cal = cal(pt)
            err = calibration_error(yt, pt, n_bins=cfg["calibration_bins"])
            err_cal = calibration_error(yt, pt_cal, n_bins=cfg["calibration_bins"])
            met = classification_metrics(yt, pt, thr)
            rows.append({
                "split": col, "split_type": col.rsplit("_s", 1)[0] if col[-1].isdigit() else col,
                "seed": int(col.rsplit("_s", 1)[1]) if col[-1].isdigit() else -1,
                "model": name, "params": json.dumps(best["params"]),
                "n_test": met["n"], "prevalence": met["prevalence"], "auroc": met["auroc"],
                "brier": met["brier"], "ece": err["ece"], "mce": err["mce"],
                "mean_predicted": err["mean_predicted"],
                "brier_platt": classification_metrics(yt, pt_cal, 0.5)["brier"],
                "ece_platt": err_cal["ece"], "mce_platt": err_cal["mce"],
                "median_nn_similarity": float(np.median(sim[col])),
            })
            tab = metric_by_bucket(yt, pt, buckets[col], edges, cfg["min_bucket_n"])
            tab.insert(0, "model", name)
            tab.insert(0, "seed", rows[-1]["seed"])
            tab.insert(0, "split", col)
            tab.insert(0, "split_type", rows[-1]["split_type"])
            bucket_rows.append(tab)
            test_scores[(col, name)] = pt
            test_y[col], test_buckets[col] = yt, buckets[col]
            if [name, col] in cfg.get("reliability_examples", []):
                c = calibration_table(yt, pt, n_bins=cfg["calibration_bins"])
                c.insert(0, "model", name)
                c.insert(1, "split", col)
                c["kind"] = "raw"
                c2 = calibration_table(yt, pt_cal, n_bins=cfg["calibration_bins"])
                c2.insert(0, "model", name)
                c2.insert(1, "split", col)
                c2["kind"] = "platt"
                curves += [c, c2]
            print(f"[m3] {col:24s} {name:12s} AUROC={met['auroc']:.3f} "
                  f"ECE={err['ece']:.3f}->{err_cal['ece']:.3f}", flush=True)

    per_run = pd.DataFrame(rows)
    per_run.round(4).to_csv(res / "per_run_metrics.csv", index=False)
    by_bucket = pd.concat(bucket_rows, ignore_index=True)
    by_bucket.round(4).to_csv(res / "auroc_by_similarity_bucket_per_run.csv", index=False)
    if curves:
        pd.concat(curves, ignore_index=True).round(4).to_csv(res / "calibration_curves.csv",
                                                             index=False)

    # ---------------------------------------------------------------- novelty: bucketed scores
    seeded = by_bucket[by_bucket["seed"] >= 0]
    bucket_summary = (seeded.groupby(["split_type", "model", "bucket", "bucket_label"])
                      .agg(n_total=("n", "sum"), seeds_scored=("auroc", "count"),
                           auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                           brier_mean=("brier", "mean"), prevalence=("prevalence", "mean"),
                           mean_predicted=("mean_predicted", "mean"))
                      .reset_index())
    # a model that carries its training prior onto novel chemistry predicts a higher blocker
    # rate than the novel molecules actually have
    bucket_summary["predicted_minus_observed"] = (bucket_summary["mean_predicted"]
                                                  - bucket_summary["prevalence"])
    bucket_summary.round(4).to_csv(res / "auroc_by_similarity_bucket.csv", index=False)

    # is the random-split advantage still there *within* a similarity bucket?
    wb = bucket_summary.pivot_table(index=["model", "bucket", "bucket_label"],
                                    columns="split_type", values="auroc_mean")
    if {"random", "group"} <= set(wb.columns):
        wb = wb.reset_index()
        wb["random_minus_group"] = wb["random"] - wb["group"]
        wb.round(4).to_csv(res / "within_bucket_gap.csv", index=False)

    shares = []
    for t in cfg["split_types"] + list(cfg.get("extra_splits", [])):
        cols = [c for c in split_cols if (c.rsplit("_s", 1)[0] == t or c == t)]
        pooled = np.concatenate([buckets[c] for c in cols])
        s = bucket_shares(pooled, nb, edges)
        s.insert(0, "split_type", t)
        shares.append(s)
    shares = pd.concat(shares, ignore_index=True)
    shares.round(4).to_csv(res / "similarity_shares.csv", index=False)

    # ---------------------------------------------------------------- calibration summary
    cal_summary = (per_run[per_run["seed"] >= 0]
                   .groupby(["split_type", "model"])[
                       ["brier", "ece", "mce", "brier_platt", "ece_platt", "mce_platt",
                        "mean_predicted", "prevalence"]]
                   .mean().reset_index())
    cal_summary["ece_reduction"] = cal_summary["ece"] - cal_summary["ece_platt"]
    cal_summary.round(4).to_csv(res / "calibration_summary.csv", index=False)

    # ---------------------------------------------------------------- gap decomposition
    mcfg = cfg["matching"]
    dec_rows = []
    for name in cfg["models"]:
        for s in cfg["seeds"]:
            src, tgt = f"random_s{s}", f"group_s{s}"
            ps, ys_ = test_scores[(src, name)], test_y[src]
            pg, yg = test_scores[(tgt, name)], test_y[tgt]
            raw_s = classification_metrics(ys_, ps, 0.5)["auroc"]
            raw_g = classification_metrics(yg, pg, 0.5)["auroc"]
            m = matched_metric(ys_, ps, test_buckets[src], test_buckets[tgt], nb,
                               n_draws=mcfg["n_draws"], seed=mcfg["seed"] + s)
            dec_rows.append({
                "model": name, "seed": s,
                "auroc_random": raw_s, "auroc_group": raw_g,
                "gap_raw": raw_s - raw_g,
                "auroc_random_simmatched": m["auroc_matched"],
                "auroc_random_simmatched_sd": m["auroc_matched_sd"],
                "gap_after_matching": m["auroc_matched"] - raw_g,
                "explained_by_similarity": (raw_s - raw_g) - (m["auroc_matched"] - raw_g),
                "matched_n": m["matched_n"],
                "unmatched_target_share": unmatched_target_share(
                    test_buckets[src], test_buckets[tgt], nb),
                "prevalence_random": float(np.mean(ys_)),
                "prevalence_group": float(np.mean(yg)),
            })
    decomposition = pd.DataFrame(dec_rows)
    decomposition.round(4).to_csv(res / "gap_decomposition_per_seed.csv", index=False)
    dec = (decomposition.groupby("model")
           .agg(auroc_random=("auroc_random", "mean"), auroc_group=("auroc_group", "mean"),
                gap_raw=("gap_raw", "mean"),
                auroc_random_simmatched=("auroc_random_simmatched", "mean"),
                gap_after_matching=("gap_after_matching", "mean"),
                gap_after_matching_sd=("gap_after_matching", "std"),
                explained_by_similarity=("explained_by_similarity", "mean"),
                matched_n=("matched_n", "mean"),
                prevalence_random=("prevalence_random", "mean"),
                prevalence_group=("prevalence_group", "mean"))
           .reset_index())
    dec["explained_fraction"] = (dec["explained_by_similarity"] / dec["gap_raw"]).where(
        dec["gap_raw"].abs() > 0.005)
    dec.round(4).to_csv(res / "gap_decomposition.csv", index=False)

    # ---------------------------------------------------------------- figures
    _fig_buckets(bucket_summary, shares, names, res, cfg)
    _fig_reliability(res, cfg)
    _fig_decomposition(dec, res)

    out = {
        "n_molecules": int(len(data)),
        "similarity_edges": list(edges),
        "bucket_labels": names,
        "min_bucket_n": cfg["min_bucket_n"],
        "calibration_bins": cfg["calibration_bins"],
        "matching": mcfg,
        "similarity_shares": json.loads(shares.round(4).to_json(orient="records")),
        "auroc_by_bucket": json.loads(bucket_summary.round(4).to_json(orient="records")),
        "within_bucket_gap": json.loads(pd.read_csv(res / "within_bucket_gap.csv")
                                        .to_json(orient="records"))
        if (res / "within_bucket_gap.csv").exists() else None,
        "calibration_summary": json.loads(cal_summary.round(4).to_json(orient="records")),
        "gap_decomposition": json.loads(dec.round(4).to_json(orient="records")),
        "environment": {"python": platform.python_version(),
                        **{p: version(p) for p in ["scikit-learn", "rdkit", "numpy", "pandas"]}},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (res / "m3_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(bucket_summary.round(3).to_string(index=False))
    print(cal_summary.round(4).to_string(index=False))
    print(dec.round(4).to_string(index=False))
    print("runtime", out["runtime_seconds"])


def _fig_buckets(bucket_summary, shares, names, res: Path, cfg: dict) -> None:
    models = [m for m in cfg["models"] if m != "prevalence"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    styles = {"random": ("o-", "tab:blue"), "group": ("s-", "tab:red"),
              "scaffoldonly": ("^--", "tab:grey")}
    for t, (st, c) in styles.items():
        sub = bucket_summary[(bucket_summary.split_type == t) & (bucket_summary.model == "rf_fp")]
        ax.errorbar(sub["bucket"], sub["auroc_mean"], yerr=sub["auroc_sd"], fmt=st, color=c,
                    capsize=3, label=t)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_xlabel("max ECFP4 Tanimoto to the training set")
    ax.set_ylabel("test AUROC within bucket")
    ax.set_title("rf_fp: AUROC falls with novelty, and the random split stays higher throughout")
    ax.legend(fontsize=8, title="split")

    ax = axes[1]
    w = 0.8 / 3
    for k, t in enumerate(["random", "group", "scaffoldonly"]):
        sub = shares[shares.split_type == t]
        ax.bar(sub["bucket"] + k * w, sub["share"], width=w, label=t)
    ax.set_xticks(np.arange(len(names)) + w, names, fontsize=8, rotation=20)
    ax.set_ylabel("share of test molecules")
    ax.set_title("Test-set novelty mix")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "auroc_by_similarity.png", dpi=110)
    plt.close(fig)


def _fig_reliability(res: Path, cfg: dict) -> None:
    path = res / "calibration_curves.csv"
    if not path.exists():
        return
    cur = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    for ax, kind, title in zip(axes, ["raw", "platt"],
                               ["Raw predicted probability",
                                "After Platt scaling fitted on validation"]):
        sub = cur[cur["kind"] == kind]
        for (m, s), g in sub.groupby(["model", "split"]):
            ax.plot(g["mean_predicted"], g["observed_positive_fraction"], "o-", ms=4,
                    label=f"{m} / {s}")
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_xlabel("mean predicted probability")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("observed fraction of blockers")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(res / "reliability.png", dpi=110)
    plt.close(fig)


def _fig_decomposition(dec, res: Path) -> None:
    d = dec[dec["model"] != "prevalence"].copy()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(d))
    ax.bar(x, d["explained_by_similarity"], width=0.6, label="explained by the similarity shift")
    ax.bar(x, d["gap_after_matching"], width=0.6, bottom=d["explained_by_similarity"],
           label="residual (split difficulty)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x, d["model"], fontsize=9)
    ax.set_ylabel("random - group test AUROC")
    ax.set_title("How much of the optimism is explained by nearest-neighbour similarity alone?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "gap_decomposition.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m3_analysis.yaml")
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    main(a.config, a.subsample, a.models)
