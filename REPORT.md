# How much does random-split validation overestimate hERG prediction on novel chemistry?

A benchmark on 13,136 curated molecules, with the optimism measured, decomposed, and traced to
its source.

> Research/education project, not for clinical or regulatory use. Binary *in vitro* hERG blockade
> at 10 µM is not a cardiotoxicity diagnosis.

---

## 1. Question

Virtual-screening models are usually reported on a random train/test split. The decision they are
actually used for — *should we make this new compound?* — concerns molecules that are structurally
unlike anything in the training set. This project measures the size of the resulting optimism on
one endpoint (hERG blockade), and then asks what the gap is made of: is it the novelty of the test
molecules, a shift in how often novel molecules block, the difficulty of the split, or something
about the training set that the split leaves behind?

Three questions, answered in order:

1. **How large is the gap?** (M2)
2. **Where does it sit?** Is accuracy a function of structural novelty, and does the model ranking
   survive? (M3)
3. **What explains it?** Can the gap be reproduced by resampling one test set to look like the
   other — on nearest-neighbour similarity (M3), and on neighbourhood density (M3b)?

## 2. Data and curation

TDC `hERG_Karim` (Karim *et al.*, *J Cheminform* 13, 60, 2021): binary labels, 1 = blocker at
IC50 < 10 µM. Downloaded at runtime, pinned by SHA-256 and re-verified on every run; raw data are
never committed.

13,445 rows → **13,136 unique molecules** (6,566 non-blockers / 6,570 blockers), after RDKit
standardization (largest organic fragment, neutralization, canonical isomeric SMILES). 845
structures changed, 277 duplicate rows merged, 16 molecules dropped for contradictory labels, 0
unparsable (`results/m1/m1_summary.json`).

Features: ECFP4 (Morgan radius 2, 2,048 bits) and 11 interpretable physicochemical descriptors
including a crude protonatable-amine count, the classic hERG pharmacophore element.

## 3. Validation design

Three split types, 80/10/10, five seeds each:

| split | grouping key | stereoisomer of a train molecule | median nearest-train Tanimoto |
|---|---|---|---|
| `random_s*` | none | 23.9% | 0.813 |
| `scaffoldonly_s*` | Bemis–Murcko scaffold | 15.0% | 0.729 |
| **`group_s*` (primary)** | scaffold **or** flat SMILES, transitively | **0.0%** | 0.690 |
| `group_largest_first` | as above, rarest scaffolds held out | 0.0% | 0.643 |

The primary key is the connected component over both leakage relations, computed with union-find,
because leakage is transitive: if A and B share a scaffold and B and C are stereoisomers,
separating A from C still leaks. 13,136 molecules form 5,982 such groups.

**A methodological finding falls out of this.** The scaffold split that most benchmarks use is
itself leaky: Bemis–Murcko scaffolds keep stereochemistry while ECFP ignores it, so 15.0% of
scaffold-split test molecules are a stereoisomer of a training molecule — indistinguishable to the
model. Closing that hole costs another 0.025 AUROC, about a third of the optimism that remained
after switching away from random splits.

Leakage controls: hyperparameters chosen on validation by AUPRC, classification thresholds chosen
on validation by balanced accuracy, scalers inside pipelines so they are fitted on training folds
only. Nothing is tuned on test. Split assignments are versioned in
`data/splits/herg_karim_splits.csv`.

## 4. Models

A prevalence baseline (predicts the training prevalence for everything; AUROC 0.500 by
construction), logistic regression and a random forest on ECFP4, and logistic regression and
histogram gradient boosting on the 11 descriptors. Small grids, all CPU, no GPU anywhere in the
project.

## 5. Results

### 5.1 The size of the optimism (M2)

Test AUROC, mean ± sd over 5 seeded splits:

| model | features | random | scaffold only (leaky) | **group (leak-free)** | random − group |
|---|---|---|---|---|---|
| prevalence baseline | – | 0.500 | 0.500 | 0.500 | 0.000 |
| logistic regression | 11 descriptors | 0.738 ± 0.010 | 0.730 ± 0.025 | 0.733 ± 0.014 | **+0.005** |
| gradient boosting | 11 descriptors | 0.858 ± 0.009 | 0.821 ± 0.021 | 0.788 ± 0.014 | +0.070 |
| logistic regression | ECFP4 | 0.868 ± 0.010 | 0.816 ± 0.027 | 0.808 ± 0.023 | +0.061 |
| **random forest** | ECFP4 | **0.923 ± 0.013** | 0.872 ± 0.025 | **0.847 ± 0.012** | **+0.076** |

The optimism is **model-dependent**, so it is not a constant penalty that can be subtracted from a
published random-split number. The random forest — the model best able to memorise specific
substructures — loses the most. The descriptor logistic regression loses nothing: it never learned
structure-specific shortcuts, so it has none to lose. The same descriptors under a flexible
booster lose 0.070, so it is the flexibility, not the feature set, that fails to transfer.

### 5.2 Accuracy decays with novelty, and the ranking inverts (M3)

Random forest test AUROC inside fixed nearest-neighbour similarity buckets (edges fixed in the
config before scoring):

| max Tanimoto to train | group share | **group** AUROC | random AUROC | observed blocker rate (group) |
|---|---|---|---|---|
| [0.0, 0.3) | 5.5% | **0.613 ± 0.073** | 0.658 ± 0.118 | 0.263 |
| [0.3, 0.4) | 8.1% | 0.698 ± 0.076 | 0.741 ± 0.037 | 0.328 |
| [0.4, 0.5) | 7.0% | 0.739 ± 0.072 | 0.795 ± 0.075 | 0.447 |
| [0.5, 0.7) | 31.6% | 0.844 ± 0.032 | 0.859 ± 0.030 | 0.505 |
| [0.7, 1.0] | 47.9% | **0.882 ± 0.016** | 0.940 ± 0.009 | 0.544 |

On the hardest split (`group_largest_first`, rarest scaffolds held out) the most novel bucket is
larger (9.2%, n = 121) and the random forest scores **0.497 there — chance**.

Two things happen at once: the model is worse on novel chemistry, *and* novel chemistry blocks
less often (26% vs 54%). The second is a base-rate shift, not a model failure.

In the most novel bucket the model ranking **inverts**: the descriptor logistic regression (0.694
± 0.052) beats the random forest (0.613 ± 0.073) in 5 of 5 paired seeds, while above Tanimoto 0.7
the random forest wins 5 of 5. Model selection on a random split therefore does not transfer to
the deployment question it is supposed to stand in for.

### 5.3 Calibration degrades out of distribution (M3)

Expected calibration error on 10 quantile bins, mean over 5 seeds:

| model | ECE random | ECE group | MCE random | MCE group | ECE group after Platt |
|---|---|---|---|---|---|
| gradient boosting, descriptors | 0.029 | 0.063 | 0.063 | 0.127 | **0.038** |
| logistic regression, ECFP4 | 0.027 | 0.049 | 0.066 | 0.105 | 0.045 |
| logistic regression, descriptors | 0.032 | 0.048 | 0.081 | 0.141 | 0.053 *(worse)* |
| random forest, ECFP4 | 0.054 | 0.056 | 0.119 | 0.127 | **0.039** |

Mean predicted probability tracks prevalence to within 0.01 under every split, so this is not a
global shift: it is a tail problem, and the maximum per-bin error roughly doubles. Confident
predictions are the ones that stop being trustworthy on novel chemistry. Platt scaling fitted on
the (group-disjoint) validation partition halves the leak-free ECE for the two over-confident
models and makes the already-calibrated one slightly worse. Being monotone, it changes no AUROC.

### 5.4 What explains the gap? (M3, M3b)

The two split types hand their models different test sets, so part of the gap is simply
composition. To measure that part, the random-split test set is resampled without replacement,
200 times, until its covariate histogram matches the group split's, and the model is rescored on
the matched subsample. Whatever survives is **not** explained by that covariate.

Two covariates were tried, with identical machinery and identical test sets:

* **max 1-NN Tanimoto to the training set** — distance to the single closest relative (M3);
* **neighbourhood density** — the number of training molecules at Tanimoto ≥ 0.4, i.e. how many
  plausible analogues the test molecule has (M3b).

Density was the hypothesis M3 ended on: two molecules can both sit at 0.6 while one has fifty
training analogues from its own series and the other has a single distant relative, and a group
split deletes whole series where a random split leaves them straddling the boundary. The splits do
differ in density — median 17 training analogues per test molecule under a random split vs 12
under the group split, and 6.7% vs 13.5% of test molecules with no analogue at all — and accuracy
does rise with it (random forest, group split: 0.668 → 0.791 → 0.865 → 0.886 across the
0 / 1–4 / 5–24 / ≥25 buckets).

Fraction of the random − group AUROC gap removed by matching (`results/m3b/matching_by_covariate.csv`):

| model | raw gap | matched on similarity (5 cells) | matched on density (4 cells) | matched on **both** (12 cells) |
|---|---|---|---|---|
| random forest, ECFP4 | 0.076 | **34%** | 10% | 33% |
| gradient boosting, descriptors | 0.070 | **43%** | 14% | 43% |
| logistic regression, ECFP4 | 0.061 | **48%** | 15% | 42% |
| logistic regression, descriptors | 0.005 | – | – | – |

**The hypothesis is not supported.** Density explains less than similarity does, and adding it to
similarity explains nothing extra: the joint match lands within noise of the similarity-only match
for every model. The reason is visible in the data — a neighbour count taken at the same 0.4
threshold is largely redundant with the maximum similarity (Spearman 0.49 under a random split,
0.71 under the group split) and is structurally nested below it: a molecule whose nearest
neighbour is below 0.4 has zero neighbours at ≥ 0.4 by definition, so 5 of the 12 grid cells are
empty.

The decisive table is the within-cell one. Inside a single (similarity × density) cell, the two
test sets hold molecules of the same novelty *and* the same neighbourhood density, so any
surviving difference cannot be test-set composition at all:

| cell (max Tanimoto × analogues) | group | random | random − group | n (group / random) |
|---|---|---|---|---|
| [0.0, 0.4) × 0 | 0.668 | 0.734 | **+0.066** | 890 / 438 |
| [0.4, 0.7) × 1–4 | 0.775 | 0.840 | **+0.065** | 997 / 559 |
| [0.4, 0.7) × 5–24 | 0.864 | 0.849 | −0.014 | 1,153 / 401 |
| [0.7, 1.0) × 1–4 | 0.848 | 0.912 | **+0.064** | 217 / 524 |
| [0.7, 1.0) × 5–24 | 0.871 | 0.930 | **+0.059** | 1,316 / 2,180 |
| [0.7, 1.0) × ≥25 | 0.897 | 0.953 | **+0.056** | 1,616 / 2,358 |

These are the six cells scorable under both split types (five of the twelve are empty by
construction, and one more is too small to score under the random split). The random-split model
is better in five of the six, by a nearly constant +0.06.

**Interpretation.** Matching is a test-side operation, and the residual is a training-side effect.
The two numbers being compared do not come from the same model: a random split leaves whole
analogue series inside the training set, so the model trained on it is simply a better model —
including on molecules that are novel relative to *its own* training set. No reweighting of the
test set can undo that, because the difference is not in which molecules are being scored but in
what the scorer was allowed to learn from.

That reframes the headline number. The 0.076 is not "the test set got harder"; roughly a third of
it is that, and the rest is "the training set got poorer". Both halves are properties of the
split, which is exactly why a split has to be chosen to match the deployment question rather than
corrected for after the fact.

## 6. What this supports, and what it does not

**Supported by the numbers here:**

- Random-split AUROC overstates leak-free scaffold-split AUROC by 0.005–0.076 on this endpoint,
  depending on the model.
- The conventional scaffold split leaks stereoisomers, worth 0.025 AUROC on the best model.
- Accuracy, calibration and model ranking all degrade with structural novelty, and the ranking
  inverts on the most novel bucket.
- Neither max 1-NN similarity nor neighbourhood density accounts for most of the gap; the residual
  behaves like a training-set effect.

**Not supported, and not claimed:**

- That these magnitudes transfer to other endpoints, assays or datasets. One dataset, one endpoint.
- That the descriptor logistic regression is "the model to use on novel chemistry". It wins in a
  bucket of ~72 molecules per seed, reported as a paired comparison precisely because the means
  alone would not carry it.
- Any clinical or regulatory claim. Binary 10 µM blockade is a screening label.
- That the training-side interpretation is proven. It is the explanation consistent with a
  near-constant within-cell gap; a direct test would hold the training set fixed and vary only the
  test composition, which these splits do not do.

## 7. Limitations

- One dataset and one endpoint; hERG Central is a different assay and is not merged in.
- Labels are binary at 10 µM, so potency is discarded upstream of this repo.
- Tautomers are not canonicalized, so some tautomer pairs are still treated as distinct molecules.
- ECFP4 ignores stereochemistry and collides at 2,048 bits; a residual 0.3% of test molecules match
  a training molecule exactly by fingerprint while being genuinely different compounds.
- Five seeds per split type; intervals are seed spreads, not bootstrapped confidence intervals.
- The novel buckets are small (~72 molecules per seed below Tanimoto 0.3), so per-bucket AUROCs are
  read as paired comparisons.
- Matching is one-directional (random → group). The random split has too few novel molecules to
  supply the reverse match.
- Density is counted at a single threshold (0.4). A lower threshold would make the joint grid less
  degenerate; it was fixed in the config in advance and not tuned afterwards.
- The dataset is near-balanced by construction, which real screening decks are not, so prevalence
  and threshold choices here do not transfer to a production cascade.

## 8. Reproducibility

Every number above comes from a script in `scripts/` writing to `results/`, on versioned splits,
on CPU. Runtimes on a laptop: M1 ≈ 6 min, M2 ≈ 8 min, M3 ≈ 6 min, M3b ≈ 6 min. 61 unit tests run
in under 20 seconds and need neither the download nor a network connection; CI runs them on every
push. Commands for Windows and macOS/Linux are in the README.

M3b was run twice end to end and produced byte-identical tables; the M3 and M3b re-fits reproduce
M2's headline AUROCs exactly (rf_fp random 0.9231, group 0.8467).

## 9. References

- Karim A. *et al.* CardioTox net: a robust predictor of hERG channel blockade. *J Cheminform*
  **13**, 60 (2021).
- Bemis G. W. & Murcko M. A. The properties of known drugs. 1. Molecular frameworks.
  *J Med Chem* **39**, 2887–2893 (1996).
- Sheridan R. P. Time-split cross-validation as a method for estimating the goodness of prospective
  prediction. *J Chem Inf Model* **53**, 783–790 (2013).
- Wallach I. & Heifets A. Most ligand-based classification benchmarks reward memorization rather
  than generalization. *J Chem Inf Model* **58**, 916–932 (2018).
- Guo C. *et al.* On calibration of modern neural networks. *ICML* (2017).
- Platt J. Probabilistic outputs for support vector machines. *Advances in Large Margin
  Classifiers* (1999).
- Huang J. *et al.* Correcting sample selection bias by unlabeled data. *NeurIPS* (2006) — the
  covariate-shift framing that the matched resampling here stands in for.
