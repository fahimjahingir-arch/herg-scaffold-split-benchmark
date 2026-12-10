"""M3b: is the missing covariate neighbourhood density rather than nearest-neighbour distance?

M3 resampled the random-split test set so that its max-Tanimoto histogram matched the group
split's, and only 34-47% of the random-vs-group AUROC gap went away. The explanation offered for
the residual was that max 1-nearest-neighbour similarity is one order statistic: two molecules can
both sit at Tanimoto 0.6 while one has fifty training analogues from its own series and the other
has a single distant relative. A random split leaves analogue series straddling the train/test
boundary; a scaffold-group split deletes them.

This run tests that directly. It counts, for every test molecule, how many training molecules sit
above a Tanimoto threshold (the neighbourhood density), then repeats the matched comparison with
density as the matching covariate, and with similarity and density jointly. The three matches use
identical machinery and identical test sets, so the explained fractions are comparable.

Usage: python scripts/run_m3b.py --config configs/m3b_density.yaml [--subsample N]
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

from hergbench.analysis import (assign_buckets, assign_count_buckets, bucket_names, bucket_shares,
                                count_bucket_names, joint_cells, matched_metric, metric_by_bucket,
                                unmatched_target_share)
from hergbench.evaluate import choose_threshold, classification_metrics
from hergbench.features import descriptors, morgan_fps, neighbour_profile
from hergbench.models import model_space, predict_scores


def load_config(path: str) -> dict:
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    cfg["paths"] = {k: os.path.expandvars(v) for k, v in cfg["paths"].items()}
    return cfg


def build_features(data: pd.DataFrame, cfg: dict, cache: Path) -> tuple[dict, list]:
    """Fingerprint matrix and descriptors (reusing the M2/M3 cache), plus bit vectors."""
    cache.mkdir(parents=True, exist_ok=True)
    fp, bvs = morgan_fps(data["smiles"], **cfg["fingerprint"])
    dkey = f"desc_{len(data)}.csv"
    if (cache / dkey).exists():
        desc = pd.read_csv(cache / dkey)
    else:
        desc = descriptors(data["smiles"])
        desc.to_csv(cache / dkey, index=False)
    return {"fp": fp.astype(np.float32), "desc": desc.to_numpy(dtype=np.float64)}, bvs


def neighbour_stats(data: pd.DataFrame, bvs: list, split_cols: list, thresholds: list,
                    cache: Path) -> tuple[dict, dict]:
    """Per split: max Tanimoto and neighbour counts from each test molecule to its own train set.

    Cached, because the all-pairs test-vs-train similarity is the expensive part of the run and
    is identical for every model.
    """
    key = cache / f"nn_profile_{len(data)}_{'_'.join(str(t) for t in thresholds)}.npz"
    have = dict(np.load(key)) if key.exists() else {}
    sim, counts = {}, {}
    for col in split_cols:
        sp = data[col].to_numpy(dtype=object)
        te = np.where(sp == "test")[0]
        ks, kc = f"sim::{col}", f"cnt::{col}"
        if ks in have and len(have[ks]) == len(te):
            sim[col], counts[col] = have[ks], have[kc]
            continue
        tr = np.where(sp == "train")[0]
        t0 = time.time()
        sim[col], counts[col] = neighbour_profile([bvs[i] for i in te], [bvs[i] for i in tr],
                                                  thresholds)
        print(f"[m3b] neighbour profile {col:12s} n_test={len(te)} n_train={len(tr)} "
              f"{time.time() - t0:.1f}s", flush=True)
    np.savez_compressed(key, **{f"sim::{c}": sim[c] for c in sim},
                        **{f"cnt::{c}": counts[c] for c in counts})
    return sim, counts


def fit_one(spec: dict, X, y, idx: dict, cfg: dict):
    """The M2/M3 protocol: tune on validation by AUPRC, keep the best fit, score test."""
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

    sim_edges = tuple(cfg["similarity_edges"])
    sim_labels = bucket_names(sim_edges)
    coarse_edges = tuple(cfg["joint_similarity_edges"])
    coarse_labels = bucket_names(coarse_edges)
    dens_edges = tuple(cfg["density_edges"])
    dens_labels = count_bucket_names(dens_edges)
    thresholds = list(cfg["density_thresholds"])
    t_idx = thresholds.index(cfg["density_threshold"])

    data = pd.read_csv(cfg["paths"]["splits_file"])
    if subsample:
        data = data.sample(n=subsample, random_state=0).reset_index(drop=True)
    cache = Path(cfg["paths"]["cache_dir"])
    feats, bvs = build_features(data, cfg, cache)
    y = data["label"].to_numpy()
    space = model_space(seed=0)

    split_cols = [f"{t}_s{s}" for t in cfg["split_types"] for s in cfg["seeds"]]
    sim, counts = neighbour_stats(data, bvs, split_cols, thresholds, cache)

    cells = {}
    for col in split_cols:
        sb = assign_buckets(sim[col], sim_edges)
        cb = assign_buckets(sim[col], coarse_edges)
        db = assign_count_buckets(counts[col][:, t_idx], dens_edges)
        assert (sb >= 0).all() and (cb >= 0).all() and (db >= 0).all(), "value outside the edges"
        cells[col] = {
            "similarity": (sb, len(sim_labels), sim_labels),
            "similarity_coarse": (cb, len(coarse_labels), coarse_labels),
            "density": (db, len(dens_labels), dens_labels),
            "joint": (joint_cells(cb, db, len(dens_labels)),
                      len(coarse_labels) * len(dens_labels),
                      [f"{s} x {d}" for s in coarse_labels for d in dens_labels]),
        }

    # ------------------------------------------------- how different are the two density mixes?
    dens_rows = []
    for t in cfg["split_types"]:
        cols = [c for c in split_cols if c.startswith(t + "_s")]
        pooled_counts = np.concatenate([counts[c][:, t_idx] for c in cols])
        pooled_sim = np.concatenate([sim[c] for c in cols])
        sh = bucket_shares(assign_count_buckets(pooled_counts, dens_edges), len(dens_labels),
                           labels=dens_labels)
        sh.insert(0, "split_type", t)
        sh["median_neighbours_in_bucket"] = [
            float(np.median(pooled_counts[assign_count_buckets(pooled_counts, dens_edges) == b]))
            if (assign_count_buckets(pooled_counts, dens_edges) == b).any() else np.nan
            for b in range(len(dens_labels))]
        dens_rows.append(sh)
        print(f"[m3b] {t:7s} median neighbours>=({cfg['density_threshold']}) "
              f"{np.median(pooled_counts):.0f}  mean {pooled_counts.mean():.1f}  "
              f"zero-neighbour share {float((pooled_counts == 0).mean()):.3f}  "
              f"median max-sim {np.median(pooled_sim):.3f}", flush=True)
    density_shares = pd.concat(dens_rows, ignore_index=True)
    density_shares.round(4).to_csv(res / "density_shares.csv", index=False)

    # density vs max similarity: how much does one tell you about the other?
    corr_rows = []
    for t in cfg["split_types"]:
        cols = [c for c in split_cols if c.startswith(t + "_s")]
        s_all = np.concatenate([sim[c] for c in cols])
        c_all = np.concatenate([counts[c][:, t_idx] for c in cols]).astype(float)
        row = {"split_type": t, "n": int(len(s_all)),
               "median_neighbours": float(np.median(c_all)),
               "mean_neighbours": float(c_all.mean()),
               "zero_neighbour_share": float((c_all == 0).mean()),
               "median_max_similarity": float(np.median(s_all)),
               "spearman_sim_vs_density": float(pd.Series(s_all).corr(pd.Series(c_all),
                                                                     method="spearman"))}
        for b, lab in enumerate(sim_labels):
            m = assign_buckets(s_all, sim_edges) == b
            row[f"median_neighbours|sim={lab}"] = float(np.median(c_all[m])) if m.any() else np.nan
            row[f"iqr_neighbours|sim={lab}"] = (
                float(np.percentile(c_all[m], 75) - np.percentile(c_all[m], 25))
                if m.any() else np.nan)
        corr_rows.append(row)
    pd.DataFrame(corr_rows).round(4).to_csv(res / "density_vs_similarity.csv", index=False)

    # ------------------------------------------------------------------- fits, then the matches
    per_run, bucket_rows, grid_rows, match_rows = [], [], [], []
    for col in split_cols:
        sp = data[col].to_numpy(dtype=object)
        idx = {p: np.where(sp == p)[0] for p in ("train", "valid", "test")}
        yt = y[idx["test"]]
        for name in cfg["models"]:
            spec = space[name]
            best, thr, pt = fit_one(spec, feats[spec["features"]], y, idx, cfg)
            met = classification_metrics(yt, pt, thr)
            seed = int(col.rsplit("_s", 1)[1])
            stype = col.rsplit("_s", 1)[0]
            per_run.append({"split": col, "split_type": stype, "seed": seed, "model": name,
                            "params": json.dumps(best["params"]), "n_test": met["n"],
                            "auroc": met["auroc"], "auprc": met["auprc"], "brier": met["brier"]})
            cells[col].setdefault("_scores", {})[name] = pt

            db, nd, _ = cells[col]["density"]
            tab = metric_by_bucket(yt, pt, db, min_n=cfg["min_bucket_n"], labels=dens_labels)
            for k, v in (("split_type", stype), ("seed", seed), ("model", name)):
                tab.insert(0, k, v)
            bucket_rows.append(tab)

            jb, nj, jlabels = cells[col]["joint"]
            gtab = metric_by_bucket(yt, pt, jb, min_n=cfg["min_bucket_n"], labels=jlabels)
            for k, v in (("split_type", stype), ("seed", seed), ("model", name)):
                gtab.insert(0, k, v)
            grid_rows.append(gtab)
            print(f"[m3b] {col:12s} {name:12s} AUROC={met['auroc']:.3f}", flush=True)

    pd.DataFrame(per_run).round(4).to_csv(res / "per_run_metrics.csv", index=False)

    by_density = pd.concat(bucket_rows, ignore_index=True)
    by_density.round(4).to_csv(res / "auroc_by_density_per_run.csv", index=False)
    dens_summary = (by_density.groupby(["split_type", "model", "bucket", "bucket_label"])
                    .agg(n_total=("n", "sum"), seeds_scored=("auroc", "count"),
                         auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                         prevalence=("prevalence", "mean"),
                         mean_predicted=("mean_predicted", "mean"))
                    .reset_index())
    dens_summary.round(4).to_csv(res / "auroc_by_density.csv", index=False)

    grid = pd.concat(grid_rows, ignore_index=True)
    grid_summary = (grid.groupby(["split_type", "model", "bucket", "bucket_label"])
                    .agg(n_total=("n", "sum"), seeds_scored=("auroc", "count"),
                         auroc_mean=("auroc", "mean"), auroc_sd=("auroc", "std"),
                         prevalence=("prevalence", "mean"))
                    .reset_index())
    grid_summary.round(4).to_csv(res / "auroc_by_similarity_and_density.csv", index=False)

    # The decisive comparison: inside one (similarity x density) cell the two test sets hold
    # molecules with the same novelty *and* the same neighbourhood density, so any surviving
    # random-minus-group difference cannot be a test-side composition effect at all. It can only
    # come from the training sets the two splits leave behind.
    cell_gap = grid_summary.pivot_table(index=["model", "bucket", "bucket_label"],
                                        columns="split_type",
                                        values=["auroc_mean", "n_total"]).reset_index()
    cell_gap.columns = ["_".join(c for c in col if c).strip() for col in cell_gap.columns]
    if "auroc_mean_random" in cell_gap and "auroc_mean_group" in cell_gap:
        cell_gap["random_minus_group"] = (cell_gap["auroc_mean_random"]
                                          - cell_gap["auroc_mean_group"])
        cell_gap.round(4).to_csv(res / "within_cell_gap.csv", index=False)

    # ------------------------------------------------------- matched comparisons per covariate
    mcfg = cfg["matching"]
    for name in cfg["models"]:
        for s in cfg["seeds"]:
            src, tgt = f"random_s{s}", f"group_s{s}"
            ps, ys_ = cells[src]["_scores"][name], y[data[src].to_numpy() == "test"]
            pg, yg = cells[tgt]["_scores"][name], y[data[tgt].to_numpy() == "test"]
            raw_s = classification_metrics(ys_, ps, 0.5)["auroc"]
            raw_g = classification_metrics(yg, pg, 0.5)["auroc"]
            for cov in ("similarity", "similarity_coarse", "density", "joint"):
                sb, nb, _ = cells[src][cov]
                tb, _, _ = cells[tgt][cov]
                m = matched_metric(ys_, ps, sb, tb, nb, n_draws=mcfg["n_draws"],
                                   seed=mcfg["seed"] + s)
                match_rows.append({
                    "model": name, "seed": s, "covariate": cov, "n_cells": nb,
                    "auroc_random": raw_s, "auroc_group": raw_g, "gap_raw": raw_s - raw_g,
                    "auroc_random_matched": m["auroc_matched"],
                    "auroc_random_matched_sd": m["auroc_matched_sd"],
                    "gap_after_matching": m["auroc_matched"] - raw_g,
                    "explained": raw_s - m["auroc_matched"],
                    "matched_n": m["matched_n"], "draws_used": m["draws_used"],
                    "unmatched_target_share": unmatched_target_share(sb, tb, nb),
                })
    matches = pd.DataFrame(match_rows)
    matches.round(4).to_csv(res / "matching_per_seed.csv", index=False)
    summary = (matches.groupby(["model", "covariate"])
               .agg(n_cells=("n_cells", "first"), auroc_random=("auroc_random", "mean"),
                    auroc_group=("auroc_group", "mean"), gap_raw=("gap_raw", "mean"),
                    auroc_random_matched=("auroc_random_matched", "mean"),
                    gap_after_matching=("gap_after_matching", "mean"),
                    gap_after_matching_sd=("gap_after_matching", "std"),
                    explained=("explained", "mean"), matched_n=("matched_n", "mean"),
                    unmatched_target_share=("unmatched_target_share", "mean"))
               .reset_index())
    summary["explained_fraction"] = (summary["explained"] / summary["gap_raw"]).where(
        summary["gap_raw"].abs() > 0.005)
    summary.round(4).to_csv(res / "matching_by_covariate.csv", index=False)

    _fig_density(dens_summary, density_shares, dens_labels, res, cfg)
    _fig_covariates(summary, res, cfg)

    out = {
        "n_molecules": int(len(data)),
        "density_threshold": cfg["density_threshold"],
        "density_edges": list(dens_edges),
        "density_labels": dens_labels,
        "similarity_edges": list(sim_edges),
        "joint_similarity_edges": list(coarse_edges),
        "matching": mcfg,
        "density_vs_similarity": json.loads(pd.DataFrame(corr_rows).round(4)
                                            .to_json(orient="records")),
        "density_shares": json.loads(density_shares.round(4).to_json(orient="records")),
        "auroc_by_density": json.loads(dens_summary.round(4).to_json(orient="records")),
        "auroc_by_similarity_and_density": json.loads(grid_summary.round(4)
                                                      .to_json(orient="records")),
        "within_cell_gap": json.loads(pd.read_csv(res / "within_cell_gap.csv")
                                      .to_json(orient="records"))
        if (res / "within_cell_gap.csv").exists() else None,
        "matching_by_covariate": json.loads(summary.round(4).to_json(orient="records")),
        "environment": {"python": platform.python_version(),
                        **{p: version(p) for p in ["scikit-learn", "rdkit", "numpy", "pandas"]}},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (res / "m3b_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(dens_summary.round(3).to_string(index=False))
    print(summary.round(4).to_string(index=False))
    print("runtime", out["runtime_seconds"])


def _fig_density(dens_summary, density_shares, dens_labels, res: Path, cfg: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    styles = {"random": ("o-", "tab:blue"), "group": ("s-", "tab:red")}
    for t, (st, c) in styles.items():
        sub = dens_summary[(dens_summary.split_type == t) & (dens_summary.model == "rf_fp")]
        ax.errorbar(sub["bucket"], sub["auroc_mean"], yerr=sub["auroc_sd"], fmt=st, color=c,
                    capsize=3, label=t)
    ax.axhline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xticks(range(len(dens_labels)), dens_labels)
    ax.set_xlabel(f"training molecules at ECFP4 Tanimoto >= {cfg['density_threshold']}")
    ax.set_ylabel("test AUROC within bucket")
    ax.set_title("rf_fp: accuracy rises with the number of training analogues")
    ax.legend(fontsize=8, title="split")

    ax = axes[1]
    w = 0.4
    for k, t in enumerate(["random", "group"]):
        sub = density_shares[density_shares.split_type == t]
        ax.bar(sub["bucket"] + k * w, sub["share"], width=w, label=t)
    ax.set_xticks(np.arange(len(dens_labels)) + w / 2, dens_labels)
    ax.set_ylabel("share of test molecules")
    ax.set_xlabel("training analogues")
    ax.set_title("The two splits hand over different\nneighbourhood densities", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(res / "auroc_by_density.png", dpi=110)
    plt.close(fig)


def _fig_covariates(summary, res: Path, cfg: dict) -> None:
    order = ["similarity", "similarity_coarse", "density", "joint"]
    models = [m for m in cfg["models"] if m != "prevalence"]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    w = 0.8 / len(order)
    x = np.arange(len(models))
    for k, cov in enumerate(order):
        vals = [float(summary[(summary.model == m) & (summary.covariate == cov)]
                      ["explained_fraction"].iloc[0]) if len(
            summary[(summary.model == m) & (summary.covariate == cov)]) else np.nan
            for m in models]
        ax.bar(x + k * w, vals, width=w, label=cov)
    ax.axhline(1.0, color="k", ls=":", lw=0.8)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xticks(x + 0.4 - w / 2, models)
    ax.set_ylabel("fraction of the random-group gap explained")
    ax.set_title("Which covariate accounts for the optimism?")
    ax.legend(fontsize=8, title="matched on")
    fig.tight_layout()
    fig.savefig(res / "explained_by_covariate.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/m3b_density.yaml")
    ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    a = ap.parse_args()
    main(a.config, a.subsample, a.models)
