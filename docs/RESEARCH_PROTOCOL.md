# Research protocol (prespecified, frozen 2026-12-16)

Written **before** any new outcome evaluation, at commit `a212743` on branch
`research/m5-protocol`. Nothing in M6+ may be run until this file is committed. Amendments are
appended with a date and a reason; nothing above is edited in place.

## Primary question

Does adding GFN2-xTB-derived quantum descriptors to strong classical features improve
**group-disjoint** generalization for binary hERG blockade (IC50 < 10 µM) on the curated
`hERG_Karim` set of 13,136 molecules?

**Expected answer: no.** The literature audit (§3, §5) found no controlled ablation showing a
gain from semiempirical QM features, and found that 3D/conformer features help only in
combination with fingerprints, if at all. The study is designed so that a null result is
informative and reportable.

## Design

- **Splits: frozen.** `data/splits/herg_karim_splits.csv` is used as-is, with original IDs.
  Primary analysis is the 5-seed `group` split (transitive closure of stereo-aware Murcko
  scaffold and flat SMILES). `group_largest_first` is reported separately as a stress split and
  **never** with a standard deviation: it is a single deterministic partition.
- **Cohorts: identical across all compared feature sets.** Any molecule whose QM calculation
  fails is excluded from *every* arm (matched complete-case), and the full-cohort classical
  baseline is reported alongside so the exclusion's effect is visible. A failure-only control
  compares classical performance on failed vs succeeded molecules.
- **Tuning:** hyperparameters chosen by group-aware inner validation on training folds only.
  Test partitions are never used for selection, calibration or threshold choice.
- **Tuning budget: frozen now** at the existing repository budget (same grids, same number of
  fits per model as M2) for every arm, so no arm can win by being searched harder.

## Metrics

- **Primary:** AUROC on the group-disjoint test partitions, averaged over the 5 seeds.
- **Secondary:** AUPRC, Brier, log loss, calibration slope and intercept, novelty-tail AUROC
  (frozen Tanimoto bins, especially < 0.3), risk-coverage.
- Prevalence varies across seeds (0.493 ± 0.031), so AUPRC and threshold-dependent metrics are
  interpreted against the per-split prevalence, never pooled naively.
- Where a novelty bin contains a single class in a seed, AUROC is **undefined and omitted**, not
  imputed; n and class counts are printed beside every binned estimate.

## Effect size

**Smallest practically meaningful effect: 0.02 AUROC** on the group-disjoint primary metric.

Justification: the existing seed-to-seed standard deviation for RF/ECFP4 on the `group` split is
0.0116, so 0.02 is a little under two seed-SDs - large enough not to be seed noise, small enough
to be plausible for a feature-set change. It is also the order of the gap between the two best
existing models (logreg_fp 0.8075 vs rf_fp 0.8467 is 0.039, i.e. twice the threshold), so 0.02
is below "changes which model you would ship" and above "indistinguishable from re-running".
A difference smaller than 0.02 is reported as **no practically meaningful difference**, whatever
its p-value.

## Inference

- Comparisons are **paired by seed and by molecule**: the same splits, the same cohorts.
- Uncertainty: paired scaffold-**group** bootstrap over held-out predictions, resampling whole
  groups. Repeated molecules across seeds are **not** independent; pooled bootstraps across
  seeds are therefore not used for inference. Group-bootstrap inference is reported on a single
  prespecified partition (`group_s0` test) with the per-seed deltas shown separately as a
  consistency check.
- **Multiplicity:** one primary comparison (classical vs classical+QM, primary metric, primary
  split). Everything else - other feature blocks, other models, novelty bins, calibration,
  risk-coverage - is **exploratory** and labelled as such in every table. No secondary result is
  promoted to a headline after the fact.
- **Negative controls:** (a) QM features permuted within training folds only; (b) an equally
  sized block of additional classical descriptors, to separate "QM information" from "more
  columns".

## Status of these partitions

The `group`, `random`, `scaffoldonly` and `group_largest_first` test partitions have already
been scored and published in this repository's README and REPORT. They are **retrospective
benchmarks**. No result computed on them is confirmatory evidence. Confirmatory status would
require a genuinely independent, deduplicated external cohort, frozen before scoring (M9), and
is not claimed until that exists.

## Stopping rules

Stop and report rather than continue if: the baseline cannot be reproduced; xTB is unavailable
or its outputs cannot be validated against reference molecules; pilot calculation coverage is
below 90% on supported molecules; the compute cap is reached; or the literature audit shows the
question already answered. A null result is acceptable; an unsupported positive result is not.
