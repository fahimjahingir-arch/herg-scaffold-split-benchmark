"""M7: the controlled representation benchmark - feature blocks, controls, paired inference.

The whole design exists to make one comparison hard to fake: **does adding QM descriptors to
strong classical features improve group-disjoint AUROC by at least 0.02?** Everything here is
a guard around that question.

* **Identical rows, identical folds.** Every block is fitted on the same matched cohort, so a
  difference in held-out AUROC comes from the features and not from who was dropped.
* **Dimension and size controls.** A QM block adds columns; adding columns can help by itself.
  So the benchmark also fits an equally sized block of *extra classical descriptors*, and a
  size-only control, and reports the QM delta against those, not only against the base.
* **A shuffled-QM negative control.** QM columns permuted within the training folds only. If
  the shuffled block "helps", the harness is leaking and no other number here means anything.
* **Selection never sees test.** Hyper-parameters and thresholds are chosen on the validation
  partition of the frozen split.
* **Paired inference over groups.** Models are compared on the same held-out molecules with a
  cluster bootstrap over evaluation groups, because molecules in a group are not independent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

#: Prefix marking QM-derived columns, so a "classical" block cannot contain one by accident.
QM_PREFIX = "qm_"
#: Columns that are QM-adjacent bookkeeping rather than quantum chemistry.
QM_CONTROL_COLUMNS = ("qm_n_heavy_atoms", "qm_n_conformers_used")


def qm_columns(df: pd.DataFrame, *, include_controls: bool = False) -> list[str]:
    cols = [c for c in df.columns if c.startswith(QM_PREFIX)]
    if include_controls:
        return cols
    return [c for c in cols if c not in QM_CONTROL_COLUMNS]


@dataclass(frozen=True)
class Block:
    """One feature set under test: its columns, and what it is allowed to claim."""

    name: str
    columns: tuple[str, ...]
    kind: str          # "classical", "qm", "control"
    description: str

    @property
    def n_features(self) -> int:
        return len(self.columns)


def build_blocks(classical: list[str], qm: list[str], extra_classical: list[str],
                 controls: list[str]) -> list[Block]:
    """The blocks the primary and secondary comparisons need.

    ``extra_classical`` must be the same length as ``qm`` and disjoint from ``classical``: it
    is the honest counterfactual for "we added N columns", and without it an improvement from
    the QM block cannot be told apart from an improvement from more columns.

    Both requirements are enforced, because violating either makes the control useless while
    leaving it looking like a result. Too few extra columns and it is not the same dimension;
    a repeated column and the block scores *identically* to ``classical``, since a tree splits
    the same way on a duplicate - so the control collapses into the primary comparison and
    still reports a plausible-looking delta.
    """
    if len(extra_classical) != len(qm):
        raise ValueError(
            f"the dimension control needs exactly as many extra classical columns as QM "
            f"columns, got {len(extra_classical)} extra for {len(qm)} QM")
    repeated = sorted(set(extra_classical) & set(classical))
    if repeated:
        raise ValueError(
            f"extra classical columns must be disjoint from the classical block; "
            f"these are in both: {repeated}")
    base = tuple(classical)
    return [
        Block("classical", base, "classical", "the existing descriptor block"),
        Block("classical+qm", base + tuple(qm), "qm",
              "classical plus QM descriptors - the primary comparison"),
        Block("classical+extra", base + tuple(extra_classical), "control",
              "classical plus an equally sized block of extra classical descriptors"),
        Block("classical+size", base + tuple(controls), "control",
              "classical plus the QM block's size/coverage controls only"),
        Block("qm_only", tuple(qm), "qm", "QM descriptors alone"),
    ]


def assert_distinct(frame: pd.DataFrame, classical: list[str], extra: list[str]) -> None:
    """Fail if any extra column carries the same values as a classical one.

    The name check in :func:`build_blocks` does not catch a column that is a renamed copy -
    ``n_heavy`` beside ``desc_heavy_atoms``, say. Only comparing values does, and it has to
    happen on the real frame rather than on names alone.
    """
    duplicates = []
    for e in extra:
        for c in classical:
            a, b = frame[e].to_numpy(float), frame[c].to_numpy(float)
            if np.allclose(a, b, rtol=0, atol=0, equal_nan=True):
                duplicates.append(f"{e} == {c}")
    if duplicates:
        raise ValueError("extra classical columns duplicate classical ones by value, which "
                         f"would make the dimension control a no-op: {duplicates}")

def matched_cohort(features: pd.DataFrame, qm: list[str]) -> tuple[pd.DataFrame, dict]:
    """Rows where every QM column is present - the complete-case cohort all blocks share.

    Returns the cohort and an audit of what was dropped. Dropping is not neutral: molecules
    without QM descriptors are the ones whose geometry could not be generated, which skews
    toward exactly the awkward chemistry a benchmark should not quietly exclude.
    """
    present = features[qm].notna().all(axis=1)
    audit = {"n_total": int(len(features)), "n_complete": int(present.sum()),
             "n_dropped": int((~present).sum()),
             "dropped_mol_ids": features.loc[~present, "mol_id"].tolist()[:50]}
    return features.loc[present].reset_index(drop=True), audit


def coverage_by_stratum(features: pd.DataFrame, qm: list[str], *,
                        strata=("n_heavy", "charge", "label", "group_s0")) -> pd.DataFrame:
    """QM coverage by size, charge, label and partition - the bias check for complete-case.

    Label is included **after the cohort was frozen** and is reported, not acted on: if
    coverage differs by label, complete-case analysis is biased in a way that matters, and the
    reader needs to see it.
    """
    present = features[qm].notna().all(axis=1)
    rows = []
    for s in strata:
        if s not in features.columns:
            continue
        key = (pd.qcut(features[s], 4, duplicates="drop")
               if s == "n_heavy" else features[s])
        grouped = present.groupby(key, observed=True)
        for value, cov in grouped.mean().items():
            rows.append({"stratum": s, "value": str(value),
                         "n": int(grouped.size()[value]), "coverage": float(cov)})
    return pd.DataFrame(rows)


def shuffle_within_train(df: pd.DataFrame, columns: list[str], *, part_col: str,
                         train_value: str = "train", seed: int = 0) -> pd.DataFrame:
    """Permute ``columns`` among training rows only - the negative control.

    Test rows keep their real values. The point is a model that cannot have learned anything
    real from these columns: if it still scores better than the base block, the gain is coming
    from the harness, not the chemistry.
    """
    out = df.copy()
    rng = np.random.default_rng(seed)
    mask = (out[part_col] == train_value).to_numpy()
    idx = np.flatnonzero(mask)
    for c in columns:
        out.loc[out.index[idx], c] = out.loc[out.index[rng.permutation(idx)], c].to_numpy()
    return out


def metrics(y_true, scores, *, threshold: float | None = None) -> dict:
    """AUROC, AUPRC, Brier. AUROC is undefined with one class and is reported as NaN."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    single_class = len(np.unique(y_true)) < 2
    out = {"n": int(len(y_true)), "prevalence": float(y_true.mean()),
           "auroc": float("nan") if single_class else float(roc_auc_score(y_true, scores)),
           "auprc": float("nan") if single_class else float(
               average_precision_score(y_true, scores)),
           "brier": float(brier_score_loss(y_true, np.clip(scores, 0, 1)))}
    return out


def paired_group_bootstrap(y_true, scores_a, scores_b, groups, *, n_boot: int = 2000,
                           seed: int = 0) -> dict:
    """Bootstrap of AUROC(a) - AUROC(b) on the same molecules, resampling whole groups.

    Groups are resampled with replacement and the metric recomputed on the resampled set.
    Resamples where either model's AUROC is undefined (one class drawn) are discarded and
    counted, never silently treated as zero difference.
    """
    y_true = np.asarray(y_true)
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    groups = np.asarray(groups)
    labels = pd.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in labels}
    rng = np.random.default_rng(seed)

    observed = float(roc_auc_score(y_true, a) - roc_auc_score(y_true, b))
    diffs, discarded = [], 0
    for _ in range(n_boot):
        drawn = rng.choice(labels, size=len(labels), replace=True)
        rows = np.concatenate([index[g] for g in drawn])
        yy = y_true[rows]
        if len(np.unique(yy)) < 2:
            discarded += 1
            continue
        diffs.append(roc_auc_score(yy, a[rows]) - roc_auc_score(yy, b[rows]))
    diffs = np.asarray(diffs)
    return {"observed_delta": observed,
            "ci_low": float(np.percentile(diffs, 2.5)) if len(diffs) else float("nan"),
            "ci_high": float(np.percentile(diffs, 97.5)) if len(diffs) else float("nan"),
            "frac_above_zero": float((diffs > 0).mean()) if len(diffs) else float("nan"),
            "n_boot": int(len(diffs)), "n_discarded": discarded,
            "n_groups": int(len(labels))}


#: The prespecified effect size, repeated here so code and protocol cannot drift apart.
MEANINGFUL_DELTA = 0.02


def verdict(delta: float, ci_low: float, ci_high: float,
            threshold: float = MEANINGFUL_DELTA) -> str:
    """Translate a delta and its interval into the protocol's own language.

    The protocol says a difference smaller than 0.02 AUROC is "no practically meaningful
    difference, whatever its p-value", so that is what this returns - and an interval that
    spans the threshold is called inconclusive rather than being rounded to a verdict.
    """
    if ci_low > threshold:
        return "meaningful improvement"
    if ci_high < -threshold:
        return "meaningful degradation"
    if abs(delta) < threshold and ci_low > -threshold and ci_high < threshold:
        return "no practically meaningful difference"
    return "inconclusive at this sample size"
