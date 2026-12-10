"""M3 analysis: where the optimism comes from.

Three questions, three tools:

* **Novelty.** Bucket test molecules by their nearest-neighbour Tanimoto similarity to the
  training set of their own split, then score each bucket separately
  (:func:`assign_buckets`, :func:`metric_by_bucket`).
* **Calibration.** Does a predicted 0.9 mean 90% on novel chemistry? Reliability bins,
  expected/maximum calibration error, and a Platt rescaling fitted on the validation partition
  only (:func:`calibration_table`, :func:`calibration_error`, :func:`fit_platt`).
* **Decomposition.** Is the random-vs-group gap just the similarity shift? Resample the
  random-split test set so its similarity distribution matches the group split's, and see how
  much of the gap survives (:func:`match_distribution`, :func:`matched_metric`).

The bucket edges are fixed in the config, not chosen after looking at the scores: a Tanimoto of
0.4 on ECFP4 is the conventional "probably unrelated" line for this fingerprint, and 0.7 is
roughly where analogue series start.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .evaluate import classification_metrics

#: left-closed, right-open similarity bucket edges; the final edge is inclusive of 1.0.
DEFAULT_SIM_EDGES = (0.0, 0.3, 0.4, 0.5, 0.7, 1.01)

#: left-closed, right-open neighbour-count edges: 0, 1-4, 5-24, 25+ training neighbours.
DEFAULT_DENSITY_EDGES = (0, 1, 5, 25, 10 ** 9)


def bucket_names(edges=DEFAULT_SIM_EDGES) -> list[str]:
    """Human-readable labels for the buckets defined by ``edges``."""
    hi = lambda v: "1.0" if v > 1.0 else f"{v:.1f}"
    return [f"[{lo:.1f},{hi(v)})" for lo, v in zip(edges[:-1], edges[1:])]


def assign_buckets(similarity, edges=DEFAULT_SIM_EDGES) -> np.ndarray:
    """Index of the bucket each similarity falls in; -1 if it falls outside ``edges``."""
    sim = np.asarray(similarity, dtype=float)
    idx = np.digitize(sim, np.asarray(edges[1:-1], dtype=float), right=False)
    idx = np.where((sim >= edges[0]) & (sim < edges[-1]), idx, -1)
    return idx.astype(int)


def count_bucket_names(edges=DEFAULT_DENSITY_EDGES) -> list[str]:
    """Labels for integer-count buckets, e.g. ``["0", "1-4", "5-24", ">=25"]``."""
    names = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi >= 10 ** 9:
            names.append(f">={lo}")
        elif hi - lo == 1:
            names.append(f"{lo}")
        else:
            names.append(f"{lo}-{hi - 1}")
    return names


def assign_count_buckets(counts, edges=DEFAULT_DENSITY_EDGES) -> np.ndarray:
    """Index of the count bucket each integer count falls in; -1 if outside ``edges``."""
    c = np.asarray(counts, dtype=float)
    idx = np.digitize(c, np.asarray(edges[1:-1], dtype=float), right=False)
    idx = np.where((c >= edges[0]) & (c < edges[-1]), idx, -1)
    return idx.astype(int)


def joint_cells(a, b, n_b: int) -> np.ndarray:
    """Row-major cell index of the two-covariate grid ``a`` x ``b``; -1 if either is -1.

    The point of flattening the grid is that the matching machinery below takes one integer
    label per molecule, so matching on a joint distribution needs no separate code path.
    """
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    return np.where((a < 0) | (b < 0), -1, a * n_b + b).astype(int)


def metric_by_bucket(y, p, buckets, edges=DEFAULT_SIM_EDGES, min_n: int = 30,
                     labels: list[str] | None = None) -> pd.DataFrame:
    """Per-bucket metrics. AUROC/AUPRC are NaN when a bucket is too small or single-class.

    Keeping the small buckets in the table with an explicit NaN is deliberate: dropping them
    would hide how little data sits at the novel end, which is itself a finding.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    buckets = np.asarray(buckets, dtype=int)
    rows = []
    for b, name in enumerate(labels if labels is not None else bucket_names(edges)):
        m = buckets == b
        n = int(m.sum())
        row = {"bucket": b, "bucket_label": name, "n": n,
               "prevalence": float(y[m].mean()) if n else np.nan,
               "mean_predicted": float(p[m].mean()) if n else np.nan}
        scorable = n >= min_n and n and len(np.unique(y[m])) == 2
        if scorable:
            met = classification_metrics(y[m], p[m], 0.5)
            row.update({k: met[k] for k in ("auroc", "auprc", "brier")})
        else:
            row.update({"auroc": np.nan, "auprc": np.nan,
                        "brier": float(np.mean((p[m] - y[m]) ** 2)) if n else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def _bin_edges(p, n_bins: int, strategy: str) -> np.ndarray:
    if strategy == "uniform":
        return np.linspace(0.0, 1.0, n_bins + 1)
    if strategy == "quantile":
        q = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
        q[0], q[-1] = 0.0, 1.0
        return np.unique(q)
    raise ValueError(f"unknown strategy {strategy!r}")


def calibration_table(y, p, n_bins: int = 10, strategy: str = "quantile") -> pd.DataFrame:
    """Reliability bins: count, mean predicted probability and observed positive fraction.

    Quantile bins are the default because predicted probabilities pile up near 0 and 1, which
    leaves uniform bins almost empty in the middle and makes the curve look better than it is.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    edges = _bin_edges(p, n_bins, strategy)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        rows.append({"bin": b, "lo": float(edges[b]), "hi": float(edges[b + 1]),
                     "n": int(m.sum()), "mean_predicted": float(p[m].mean()),
                     "observed_positive_fraction": float(y[m].mean())})
    return pd.DataFrame(rows)


def calibration_error(y, p, n_bins: int = 10, strategy: str = "quantile") -> dict:
    """Expected and maximum calibration error, plus overall mean predicted vs observed."""
    tab = calibration_table(y, p, n_bins=n_bins, strategy=strategy)
    gap = (tab["mean_predicted"] - tab["observed_positive_fraction"]).abs()
    w = tab["n"] / tab["n"].sum()
    return {"ece": float((w * gap).sum()), "mce": float(gap.max()),
            "mean_predicted": float(np.mean(p)), "observed_prevalence": float(np.mean(y)),
            "n_bins_used": int(len(tab))}


def _logit(p, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def fit_platt(y_valid, p_valid):
    """Platt scaling (1-D logistic regression on the logit) fitted on validation scores.

    Returns a callable mapping raw probabilities to rescaled ones. Fitting on validation and
    applying to test is the whole point: a recalibration fitted on test cannot tell you whether
    calibration transfers to unseen chemistry.
    """
    y = np.asarray(y_valid).astype(int)
    x = _logit(p_valid).reshape(-1, 1)
    if len(np.unique(y)) < 2 or np.allclose(x, x[0]):
        return lambda p: np.asarray(p, dtype=float)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(x, y)
    return lambda p: lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def match_distribution(source_buckets, target_buckets, n_buckets: int, rng) -> np.ndarray:
    """Indices of a subsample of ``source`` whose bucket proportions match ``target``.

    Sampling is without replacement, so the subsample is a genuine subset of the source test set.
    Its size is set by the scarcest bucket relative to the target proportion, which is why the
    matched comparison is always smaller (and noisier) than the raw one.

    If the target puts weight on a bucket the source cannot fill at all, that weight is dropped
    and the remaining target is renormalized; :func:`unmatched_target_share` reports how much was
    dropped, so a partial match is never passed off as a complete one.
    """
    src = np.asarray(source_buckets, dtype=int)
    tgt = np.asarray(target_buckets, dtype=int)
    counts_s = np.array([(src == b).sum() for b in range(n_buckets)], dtype=float)
    q = np.array([(tgt == b).sum() for b in range(n_buckets)], dtype=float)
    q = q / q.sum()
    usable = (q > 0) & (counts_s > 0)
    if not usable.any():
        return np.array([], dtype=int)
    q = np.where(usable, q, 0.0)
    q = q / q.sum()
    total = np.floor(np.min(counts_s[usable] / q[usable]))
    take = np.minimum(np.round(total * q).astype(int), counts_s.astype(int))
    out = []
    for b in range(n_buckets):
        if take[b] <= 0:
            continue
        pool = np.where(src == b)[0]
        out.append(rng.choice(pool, size=take[b], replace=False))
    return np.sort(np.concatenate(out)) if out else np.array([], dtype=int)


def unmatched_target_share(source_buckets, target_buckets, n_buckets: int) -> float:
    """Fraction of the target distribution sitting in buckets the source cannot supply."""
    src = np.asarray(source_buckets, dtype=int)
    tgt = np.asarray(target_buckets, dtype=int)
    missing = [b for b in range(n_buckets) if (tgt == b).any() and not (src == b).any()]
    return float(np.isin(tgt, missing).mean())


def matched_metric(y, p, source_buckets, target_buckets, n_buckets: int,
                   metric: str = "auroc", n_draws: int = 200, seed: int = 0) -> dict:
    """Mean and sd of ``metric`` over repeated similarity-matched subsamples of the source set."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    vals, sizes = [], []
    for _ in range(n_draws):
        take = match_distribution(source_buckets, target_buckets, n_buckets, rng)
        if len(take) < 2 or len(np.unique(y[take])) < 2:
            continue
        vals.append(classification_metrics(y[take], p[take], 0.5)[metric])
        sizes.append(len(take))
    if not vals:
        return {metric + "_matched": np.nan, metric + "_matched_sd": np.nan,
                "matched_n": 0, "draws_used": 0}
    return {metric + "_matched": float(np.mean(vals)), metric + "_matched_sd": float(np.std(vals)),
            "matched_n": int(np.mean(sizes)), "draws_used": int(len(vals))}


def bucket_shares(buckets, n_buckets: int, edges=DEFAULT_SIM_EDGES,
                  labels: list[str] | None = None) -> pd.DataFrame:
    """Fraction of a set falling in each similarity bucket."""
    b = np.asarray(buckets, dtype=int)
    names = labels if labels is not None else bucket_names(edges)
    return pd.DataFrame({"bucket": range(n_buckets),
                         "bucket_label": [names[i] for i in range(n_buckets)],
                         "n": [int((b == i).sum()) for i in range(n_buckets)],
                         "share": [float((b == i).mean()) for i in range(n_buckets)]})
