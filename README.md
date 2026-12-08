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
3. **Ranking survives, absolute numbers do not.** The model ordering is unchanged across split
   types, so a random split can still pick the better architecture. It cannot tell you what
   accuracy to expect on a new chemical series.
4. **Sanity checks pass.** The prevalence baseline scores AUROC exactly 0.500 under every split,
   and its AUPRC equals test prevalence to three decimals.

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
```
macOS/Linux:
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
LOCALAPPDATA="$HOME/.local/share" .venv/bin/python scripts/run_m1.py --config configs/m1_data.yaml
LOCALAPPDATA="$HOME/.local/share" .venv/bin/python scripts/run_m2.py --config configs/m2_models.yaml
```
M1 takes about 6 minutes (the all-pairs similarity audit dominates) and M2 about 8 minutes, on a
laptop CPU with no GPU. `run_m2.py --subsample 1200` is a 1-minute smoke test. 39 unit tests run in
under 10 seconds and need neither the download nor a network connection.

## Layout
```
src/hergbench/   data (checksummed download), curate, features, splits, models, evaluate
scripts/         run_m1.py (curation + splits), run_m2.py (models)
configs/         one YAML per milestone
data/splits/     versioned split assignments
results/m1/      curation audit, split audit, figures
results/m2/      per-run and summary metrics, optimism table, figure, saved test scores
tests/           39 unit tests on synthetic molecules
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
- The dataset is near-balanced by construction, which real screening decks are not, so prevalence
  and threshold choices here do not transfer to a production cascade.

## Status

- [x] **M1** curation, scaffolds, leak-free grouping, versioned splits, split audit
- [x] **M2** baselines and models across split types, with the optimism measured
- [ ] **M3** performance vs nearest-neighbour similarity, calibration, decomposition of the gap
- [ ] **M4** REPORT.md and interview notes

## License

MIT. See `LICENSE`.
