# Interview cheat sheet

A compressed account of this repo: what it claims, how it was built, what was decided and why,
and the questions it invites. Numbers here are the ones in `REPORT.md` and under `results/`.

## The one-minute version

A hERG blocker benchmark on 13,136 curated molecules that asks how much random-split validation
flatters a model relative to a leak-free scaffold split. The answer is 0.005–0.076 AUROC depending
on the model, and the best model loses the most. Along the way: the conventional scaffold split
turned out to leak stereoisomers (15% of its test set), worth another 0.025; accuracy, calibration
and even the *ranking* of models degrade with structural novelty; and a matched-resampling
decomposition shows that only about a third of the gap is the test set being harder. The rest
behaves like a training-set effect — a random split leaves analogue series in the training data,
so it produces a better model, not just an easier test.

## Key decisions and why

| Decision | Why | What it cost |
|---|---|---|
| Group by scaffold **or** flat SMILES, transitively (union-find) | Leakage is transitive, and ECFP ignores stereochemistry, so a scaffold-only split leaves stereoisomer pairs straddling the boundary | 15.0% → 0.0% stereoisomer leakage; 0.025 AUROC of apparent performance |
| Similarity bucket edges fixed in the config before scoring | Choosing them after seeing the curve is a garden-of-forking-paths problem | Edges are not optimal for any particular figure |
| Matched **resampling** rather than importance weighting | Every reported number stays a plain AUROC on a real set of molecules | Smaller, noisier comparison (~477 vs 1,315 molecules); sd over 200 draws reported |
| Platt scaling fitted on validation only | A recalibration fitted on test cannot answer "does calibration transfer to unseen chemistry?" | Needed a re-fit in M3 because M2 stored test scores only |
| Thresholds chosen on validation by balanced accuracy | Reporting sensitivity/specificity at a test-tuned cut-off is a standard way to inflate a benchmark | Thresholds are not optimal on test, which is the point |
| Prevalence baseline in every table | Fixes the floor: AUROC 0.500 by construction, AUPRC = prevalence | Nothing; it is cheap and it catches bugs |
| Density counted at Tanimoto ≥ 0.4 | The conventional "probably unrelated" line for ECFP4, fixed in advance | Structurally nested inside the similarity axis, which is part of why the joint match adds nothing |

## The four questions to be ready for

**1. Why does matching on similarity leave most of the gap?**
Because matching is a test-side operation and the residual is training-side. The random-split and
group-split AUROCs come from two different models. A random split leaves whole analogue series
inside the training set, so that model is better everywhere — including inside a fixed
(similarity × density) cell, where it wins by a near-constant +0.06 in five of six comparable
cells. No reweighting of the test set can remove a difference in what the model was allowed to
learn. M3b tested the obvious alternative covariate (neighbourhood density) and it explained
*less* than similarity (10–15% vs 34–48%), with no gain when both were used together.
*Read:* Sheridan 2013 (time-split validation); Huang et al. 2006 (covariate shift and why
reweighting assumes the labelling function is fixed).

**2. What is a model-selection claim worth if the ranking inverts?**
On this data A > B holds on average and reverses on the subset that matches the deployment
question. Below Tanimoto 0.3 the descriptor logistic regression beats the ECFP random forest in
5 of 5 paired seeds; above 0.7 the random forest wins 5 of 5. So selection has to happen on the
distribution you will deploy on, not the one that is cheapest to hold out. Note the honest caveat:
~72 molecules per seed, which is why it is reported as a paired comparison.
*Read:* Wallach & Heifets 2018; Kapoor & Narayanan 2023 (*Patterns*) on leakage in ML-based science.

**3. ECE vs MCE, and why "mean predicted = prevalence" is not calibration.**
A model can have a perfect average predicted probability and be badly calibrated, because
over-confidence at the top and bottom cancels in the mean. ECE is the bin-count-weighted mean gap,
MCE the worst bin. Here the means match prevalence to within 0.01 under every split while MCE
roughly doubles under the leak-free split: the failure is in the confident tails, which is exactly
where a screening decision gets made. Quantile bins, because the predictions pile up at 0 and 1.
*Read:* Guo et al. 2017; Naeini et al. 2015; Gneiting & Raftery 2007 (proper scoring rules).

**4. Why must Platt scaling be fitted off the test set, and why does it not move AUROC?**
It is a monotone one-dimensional logistic map of the score, so it cannot reorder predictions:
AUROC is invariant and only the probability axis moves. Fitting it on test would be choosing the
correction with the data you then report. Fitting it on a *group-disjoint* validation partition
makes "does recalibration transfer to unseen chemistry?" a real question — and the answer is: for
an over-confident model yes (ECE roughly halved), for an already-calibrated one it adds noise.
*Read:* Platt 1999; Niculescu-Mizil & Caruana 2005.

## Numbers worth remembering

- 13,445 rows → 13,136 unique molecules → 5,982 leakage groups; 50.0% blockers.
- Random forest on ECFP4: **0.923** random / 0.872 scaffold-only / **0.847** group / 0.815 hardest.
- Stereoisomer leakage in a scaffold-only split: **15.0%** of test molecules; closing it costs 0.025.
- Descriptor logistic regression: random − group = **+0.005**. It has no shortcuts to lose.
- Most novel bucket (Tanimoto < 0.3): random forest **0.613**, and **0.497 — chance** on the
  hardest split.
- Gap explained by matching: similarity **34–48%**, density 10–15%, both together no better.
- Within-cell random − group gap: **+0.06**, in five of six comparable cells.
- Blocker rate by novelty: 0.263 (< 0.3) vs 0.544 (≥ 0.7) — a base-rate shift, not only a model
  failure.
- 61 unit tests, green; M1 6 min, M2 8 min, M3 6 min, M3b 6 min, all CPU.

## Weak points to own before someone else finds them

- One dataset, one endpoint, five seeds. No bootstrap intervals.
- The novel buckets are small; the inverted ranking rests on a paired 5-of-5, not on a wide margin.
- The training-side interpretation is the explanation consistent with the within-cell constancy,
  not a proof. The clean test would hold the training set fixed and vary only the test
  composition.
- Density was counted at one threshold, chosen in advance. A lower threshold would de-degenerate
  the joint grid and is the obvious next experiment.
- Tautomers are not canonicalized, and ECFP4 collides at 2,048 bits (0.3% residual exact matches,
  inspected by hand and genuinely different compounds).
- No GNN or pretrained-chemistry baseline. It would be a fair ask; the argument for leaving it out
  is that the question is about splits, and a fifth model with its own tuning budget would not
  change the comparison between splits.

## Commands

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python scripts\run_m1.py --config configs\m1_data.yaml      # curation + splits
.venv\Scripts\python scripts\run_m2.py --config configs\m2_models.yaml    # the optimism
.venv\Scripts\python scripts\run_m3.py --config configs\m3_analysis.yaml  # where it sits
.venv\Scripts\python scripts\run_m3b.py --config configs\m3b_density.yaml # what explains it
```

`--subsample N` on M2/M3/M3b gives a one-minute smoke run that writes to a `*_smoke` results
directory and never overwrites a real result.
