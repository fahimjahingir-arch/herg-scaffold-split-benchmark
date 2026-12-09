# hERG scaffold-split benchmark

**Question:** how much does random-split validation overestimate a model's ability to predict hERG
blockade for *structurally novel* compounds?

**Answer, measured here:** for the best model (random forest on ECFP4), test AUROC falls from
**0.923 ± 0.013** under a random split to **0.847 ± 0.012** under a leak-free scaffold-disjoint
split. A random split therefore flatters this model by **0.076 AUROC**. On the hardest split
(rarest scaffolds held out) it falls further, to **0.815**.

A second, methodological result: the scaffold split most benchmarks use is itself leaky. Because
Bemis-Murcko scaffolds keep stereochemistry while ECFP fingerprints ignore it, **15.0% of
scaffold-split test molecules were a stereoisomer of a training molecule**. Removing that leakage
costs another **0.025 AUROC** — about a third of the optimism that remained after switching away
from random splits.

A third result, from the breakdown in M3: only **34%** of that 0.076 is explained by the shift in
nearest-neighbour similarity between the two test sets. And on the 5.5% of test molecules that are
genuinely novel (Tanimoto < 0.3 to anything in training), the random forest falls to **0.613** and
is beaten, in 5 of 5 seeds, by the logistic regression on 11 physicochemical descriptors that is
the weakest model everywhere else.

> Research/education project, not for clinical or regulatory use. Binary *in vitro* hERG blockade
> is not a cardiotoxicity diagnosis.

![AUROC by split type](results/m2/auroc_by_split_type.png)

## Results

Test AUROC, mean ± sd over 5 seeded splits (`results/m2/summary_by_split_type.csv`):

| model | features | random | scaffold only (leaky) | **group (leak-free)** | random − group |
|---|---|---|---|---|---|
| prevalence baseline | – | 0.500 | 0.500 | 0.500 | 0.000 |
| logistic regression | 11 descriptors | 0.738 ± 0.010 | 0.730 ± 0.025 | 0.733 ± 0.014 | **+0.005** |
| gradient boosting | 11 descriptors | 0.858 ± 0.009 | 0.821 ± 0.021 | 0.788 ± 0.014 | +0.070 |
| logistic regression | ECFP4 | 0.868 ± 0.010 | 0.816 ± 0.027 | 0.808 ± 0.023 | +0.061 |
| **random forest** | ECFP4 | **0.923 ± 0.013** | 0.872 ± 0.025 | **0.847 ± 0.012** | **+0.076** |

What this says:

1. **The optimism is real and model-dependent.** It is not a constant "scaffold-split penalty" you
   can subtract. The random forest, the model best able to memorise specific substructures, loses
   the most.
2. **The gap is a property of the representation, not only of the split.** Logistic regression on
   11 interpretable physicochemical descriptors scores the *same* on novel scaffolds as on random
   ones (+0.005). It never learned structure-specific shortcuts, so it has none to lose. The same
   descriptors with a flexible booster lose 0.070, so the flexibility, not the feature set, is what
   fails to transfer.
3. **Ranking survives in aggregate — but not on the novel tail.** Scoring each split as a whole
   leaves the model ordering unchanged, so a random split can still pick the better architecture
   on average. Restricted to the test molecules that are genuinely novel, the ordering inverts
   (M3 below).
4. **Sanity checks pass.** The prevalence baseline scores AUROC exactly 0.500 under every split,
   and its AUPRC equals test prevalence to three decimals.

## Where the optimism comes from (M3)

M2 measured the gap. M3 asks what it is made of: structural novelty, a prevalence shift, or
something else. Everything below comes from `scripts/run_m3.py` (`results/m3/`, 363 s), which
re-fits the M2 models under the identical protocol and additionally keeps the validation scores
and the nearest-neighbour similarity of every test molecule to its own split's training set.

![AUROC by nearest-neighbour similarity](results/m3/auroc_by_similarity.png)

### 1. Accuracy decays with structural novelty

Random forest on ECFP4, test AUROC within each similarity bucket, mean ± sd over 5 seeds
(`results/m3/auroc_by_similarity_bucket.csv`):

| max Tanimoto to train | group test share | **group** AUROC | random test share | random AUROC | observed blocker rate (group) |
|---|---|---|---|---|---|
| [0.0, 0.3) | 5.5% | **0.613 ± 0.073** | 2.3% | 0.658 ± 0.118 | 0.263 |
| [0.3, 0.4) | 8.1% | 0.698 ± 0.076 | 4.3% | 0.741 ± 0.037 | 0.328 |
| [0.4, 0.5) | 7.0% | 0.739 ± 0.072 | 3.2% | 0.795 ± 0.075 | 0.447 |
| [0.5, 0.7) | 31.6% | 0.844 ± 0.032 | 13.1% | 0.859 ± 0.030 | 0.505 |
| [0.7, 1.0] | 47.9% | **0.882 ± 0.016** | 77.1% | 0.940 ± 0.009 | 0.544 |

The buckets are fixed in `configs/m3_analysis.yaml` before scoring, not chosen afterwards.

On the hardest split (`group_largest_first`, rarest scaffolds held out) the most novel bucket is
larger (9.2%, n = 121) and the random forest reaches **AUROC 0.497 there — chance**.

Two things are happening at once: the model is worse on novel chemistry, *and* novel chemistry is
less often a blocker (26% vs 54%). The second is a base-rate shift, not a model failure, and the
prevalence baseline shows how large it is on its own.

### 2. On novel chemistry the model ranking inverts

In the most novel bucket of the leak-free split, the *weakest* overall model is the best one:

| model | AUROC, [0.0, 0.3) | AUROC, [0.7, 1.0] | overall (group) |
|---|---|---|---|
| **logistic regression, 11 descriptors** | **0.694 ± 0.052** | 0.755 ± 0.017 | 0.733 |
| gradient boosting, descriptors | 0.609 ± 0.133 | 0.825 ± 0.020 | 0.788 |
| logistic regression, ECFP4 | 0.621 ± 0.077 | 0.848 ± 0.024 | 0.808 |
| random forest, ECFP4 | 0.613 ± 0.073 | **0.882 ± 0.016** | **0.847** |

Paired by seed, the descriptor logistic regression beats the random forest in the novel bucket in
**5 of 5 seeds** (margins 0.007–0.130), and loses to it in the most similar bucket in 5 of 5
(margins 0.116–0.148). The seed spread is wide because the bucket holds only ~72 molecules per
seed, which is why the paired comparison is reported rather than the means alone.

So "pick the architecture on a random split, then re-estimate its accuracy on a scaffold split" is
not safe either. If the deployment question is *novel series*, the selection has to be made on
novel molecules.

### 3. Only a third to a half of the gap is the similarity shift

The two split types hand their models different test-set novelty mixes (77% vs 48% in the most
similar bucket). To separate that from everything else, the random-split test set is resampled
without replacement, 200 times, so its bucket proportions match the group split's, and the model
is rescored on the matched subsample (~477 molecules, `results/m3/gap_decomposition.csv`):

| model | random | group | raw gap | random, similarity-matched | gap after matching | explained by the similarity shift |
|---|---|---|---|---|---|---|
| gradient boosting, descriptors | 0.858 | 0.788 | 0.070 | 0.827 | 0.039 ± 0.021 | 44% |
| logistic regression, ECFP4 | 0.868 | 0.808 | 0.061 | 0.840 | 0.032 ± 0.022 | 47% |
| **random forest, ECFP4** | 0.923 | 0.847 | **0.076** | 0.897 | **0.050 ± 0.020** | **34%** |
| logistic regression, descriptors | 0.738 | 0.733 | 0.005 | 0.730 | −0.004 ± 0.017 | – |

![gap decomposition](results/m3/gap_decomposition.png)

**Most of the optimism is not the novelty mix.** The random-split random forest is better than the
group-split one *inside every bucket* (+0.044, +0.043, +0.056, +0.015, +0.058 from novel to
similar; `results/m3/within_bucket_gap.csv`), and the same comparison for the descriptor logistic
regression is flat or negative (−0.079, −0.024, +0.073, −0.002, −0.010).

The interpretation: max 1-nearest-neighbour Tanimoto is a weak summary of the shift. Two test
molecules can both sit at 0.6 while one has fifty training analogues from its own series and the
other has a single distant relative. A random split leaves whole analogue series intact on both
sides; a group split removes the series. Matching on a single similarity statistic cannot undo
that, and the residual is largest for the model that exploits series the hardest.

Prevalence is 0.500 (random) vs 0.493 (group), so the gap is not a class-balance artefact.

### 4. Calibration degrades out of distribution, and recalibration only partly fixes it

Expected calibration error on 10 quantile bins, mean over 5 seeds
(`results/m3/calibration_summary.csv`):

| model | ECE random | ECE group | MCE random | MCE group | ECE group after Platt |
|---|---|---|---|---|---|
| gradient boosting, descriptors | 0.029 | 0.063 | 0.063 | 0.127 | **0.038** |
| logistic regression, ECFP4 | 0.027 | 0.049 | 0.066 | 0.105 | 0.045 |
| logistic regression, descriptors | 0.032 | 0.048 | 0.081 | 0.141 | 0.053 *(worse)* |
| random forest, ECFP4 | 0.054 | 0.056 | 0.119 | 0.127 | **0.039** |

![reliability](results/m3/reliability.png)

- Mean predicted probability tracks the test prevalence to within 0.01 under every split, so the
  miscalibration is **not** a global shift. It sits in the tails: the maximum per-bin error roughly
  doubles under the leak-free split. Confident predictions are the ones that stop being trustworthy
  on novel chemistry.
- Within the most novel bucket, every model predicts a higher blocker rate than is observed
  (random forest +0.117, descriptor logistic regression +0.159). The constant baseline is off by
  +0.238 there, so the models do track part of the base-rate shift — just not all of it.
- Platt scaling **fitted on the validation partition only** (never on test) cuts the leak-free ECE
  roughly in half for the two flexible models, and makes the already-calibrated descriptor logistic
  regression slightly worse. Recalibration is worth doing for an over-confident model and is not a
  free action otherwise. Because it is monotone, no AUROC changes.

## Data

TDC `hERG_Karim`: binary hERG blockade (1 = blocker, IC50 < 10 µM), from
Karim A. *et al.*, *J Cheminform* **13**, 60 (2021),
[doi:10.1186/s13321-021-00541-z](https://doi.org/10.1186/s13321-021-00541-z), distributed by
[Therapeutics Data Commons](https://tdcommons.ai/) via Harvard Dataverse. The loader pins the file
by SHA-256 and re-verifies it on every run. Raw data are downloaded at runtime and never committed.

Curation (`results/m1/m1_summary.json`): 13,445 rows → **13,136 unique molecules**
(6,566 non-blockers / 6,570 blockers). RDKit cleanup, largest organic fragment, neutralization,
canonical isomeric SMILES. 845 structures changed, 277 duplicate rows merged, 16 molecules dropped
for contradictory labels, 0 unparsable.

## Validation design

Three split types, each 80/10/10 over 5 seeds:

| split | grouping key | stereoisomer of a train molecule | median nearest-train Tanimoto |
|---|---|---|---|
| `random_s*` | none | 23.9% | 0.813 |
| `scaffoldonly_s*` | Bemis-Murcko scaffold | 15.0% | 0.729 |
| **`group_s*` (primary)** | scaffold **or** flat SMILES, transitively | **0.0%** | 0.690 |
| `group_largest_first` | as above, rarest scaffolds held out | 0.0% | 0.643 |

The primary key is the connected component over both leakage relations (union-find), because
leakage is transitive: if A and B share a scaffold and B and C are stereoisomers, separating A
from C still leaks. 13,136 molecules form 5,982 such groups.

A residual 0.3% of test molecules still match a training molecule exactly by fingerprint. These
were inspected by hand and are genuinely different compounds (pyrrolidine vs piperidine,
cyclopentyl vs cyclohexyl, one regioisomer pair) that collide in hashed ECFP4. That is a limit of
the representation, not of the split.

**Leakage controls:** hyperparameters are chosen on the validation partition by AUPRC;
classification thresholds are chosen on the validation partition by balanced accuracy; scalers sit
inside scikit-learn pipelines so they are fitted on training folds only. Nothing is tuned on test.
Split assignments are versioned in `data/splits/herg_karim_splits.csv` so every number here can be
recomputed on exactly the same partitions.

## Reproduce

Windows (PowerShell):
```powershell
py -3 -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\run_m1.py --config configs\m1_data.yaml
.venv\Scripts\python scripts\run_m2.py --config configs\m2_models.yaml
.venv\Scripts\python scripts\run_m3.py --config configs\m3_analysis.yaml
```
macOS/Linux:
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
LOCALAPPDATA="$HOME/.local/share" .venv/bin/python scripts/run_m1.py --config configs/m1_data.yaml
LOCALAPPDATA="$HOME/.local/share" .venv/bin/python scripts/run_m2.py --config configs/m2_models.yaml
LOCALAPPDATA="$HOME/.local/share" .venv/bin/python scripts/run_m3.py --config configs/m3_analysis.yaml
```
M1 takes about 6 minutes (the all-pairs similarity audit dominates), M2 about 8 minutes and M3
about 6 minutes, on a laptop CPU with no GPU. `run_m2.py --subsample 1200` and
`run_m3.py --subsample 1500` are 1-minute smoke tests. 55 unit tests run in under 20 seconds and
need neither the download nor a network connection.

Every M3 number is deterministic given the versioned split file: the fits are seeded, and the
matched resampling takes its seed from the config.

## Layout
```
src/hergbench/   data (checksummed download), curate, features, splits, models, evaluate, analysis
scripts/         run_m1.py (curation + splits), run_m2.py (models), run_m3.py (where the gap comes from)
configs/         one YAML per milestone
data/splits/     versioned split assignments
results/m1/      curation audit, split audit, figures
results/m2/      per-run and summary metrics, optimism table, figure, saved test scores
results/m3/      similarity buckets, within-bucket gaps, calibration, gap decomposition, figures
tests/           55 unit tests on synthetic molecules
prototypes/      the initial starter script this project grew from (kept for reference)
```

## Limitations

- One dataset and one endpoint. hERG Central is a different screening assay and is not merged in.
- Labels are binary at 10 µM; potency information is discarded upstream of this repo.
- Tautomers are not canonicalized (slow, and it can change scaffolds), so some tautomer pairs may
  still be treated as distinct molecules.
- ECFP4 ignores stereochemistry and collides at 2,048 bits. A stereo-aware or learned
  representation would need its own grouping audit.
- Five seeds per split type; confidence intervals are not bootstrapped.
- The novel similarity buckets are small (~72 molecules per seed below Tanimoto 0.3), so
  per-bucket AUROCs carry wide seed-to-seed spread and are read as paired comparisons.
- The gap decomposition matches on max 1-nearest-neighbour Tanimoto only. It does not match on
  neighbour *density* or series size, which the within-bucket residual suggests is the larger
  part of the shift. Matching in the other direction (group test set onto the random mix) is not
  reported: the random split has too few novel molecules to supply it.
- The dataset is near-balanced by construction, which real screening decks are not, so prevalence
  and threshold choices here do not transfer to a production cascade.

## Status

- [x] **M1** curation, scaffolds, leak-free grouping, versioned splits, split audit
- [x] **M2** baselines and models across split types, with the optimism measured
- [x] **M3** performance vs nearest-neighbour similarity, calibration, decomposition of the gap
- [ ] **M4** REPORT.md and interview notes

## License

MIT. See `LICENSE`.
