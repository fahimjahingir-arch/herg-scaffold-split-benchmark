# M7 on the frozen subset: QM descriptors do not help, and the test set is too small to say more

Run on the 2,407-molecule subset frozen and committed (`b10b35e`) **before** any model was
fitted. Primary comparison and the 0.02 kcal-free AUROC threshold come from
`docs/RESEARCH_PROTOCOL.md`, written before any outcome was seen.

## The primary result

`classical+qm` against `classical`, HistGradientBoosting, frozen `group_s0` test partition,
237 molecules after complete-case matching:

| | AUROC |
|---|---|
| classical (11 descriptors) | **0.757** |
| classical + QM (32 features) | **0.752** |
| **delta** | **-0.0054** (95% cluster-bootstrap CI **-0.057 to +0.054**) |

**Verdict by the prespecified rule: inconclusive at this sample size.** Not a null - the
interval spans the 0.02 threshold in both directions, so this subset cannot distinguish "no
effect" from "a meaningful effect either way". Saying "QM does not help" as a finding would
overclaim; what the data support is "no evidence that it helps, and no power to exclude a
moderate effect".

Logistic regression agrees in direction and is tighter: -0.0078 (CI -0.031 to +0.014).

## What the controls say

| comparison | delta (hgb) | reading |
|---|---|---|
| QM vs equally many extra classical columns | **+0.0056** (CI -0.054 to +0.066) | adding 21 QM columns is no worse, and no better, than adding 21 more ordinary descriptors |
| QM vs size/coverage controls only | -0.0022 | the QM block adds nothing over its own bookkeeping columns |
| **shuffled-QM vs classical** (negative control) | -0.0296 | the harness is not leaking: permuted QM does not help |
| QM alone vs classical | **-0.167** (CI -0.280 to -0.061) | **meaningful degradation** - QM descriptors alone are much worse than 11 classical ones |

The negative control is the one that licenses reading the rest: if permuting QM within the
training rows had improved the model, every other number here would have been an artefact.

## Consistency across the other frozen splits (exploratory)

Same subset, same features, the other four frozen split seeds. These share molecules, so they
are **not** independent replications and are never pooled:

| split | logreg delta | hgb delta |
|---|---|---|
| group_s1 | -0.0164 | -0.0275 |
| group_s2 | -0.0189 | -0.0033 |
| group_s3 | -0.0001 | -0.0097 |
| group_s4 | -0.0003 | +0.0141 |

**Seven of eight deltas are negative**, all small. The direction is consistent; the magnitude
is never close to the 0.02 threshold except in one seed. This is what "no effect" looks like
when it is not yet provable.

## Coverage and what was dropped

- 2,407 molecules in the subset; **37 (1.5%) have no QM descriptors** because ETKDGv3 could not
  embed them. The matched complete-case cohort is 2,370 molecules, and the test partition falls
  from 240 to 237.
- The full-cohort classical baseline (0.758 on 240) and the matched one (0.757 on 237) differ by
  0.001, so complete-case matching is not what produced this result.
- Coverage by size, charge, partition and label is in `qm_coverage_by_stratum.csv`.

## What this does and does not settle

- It does **not** settle the research question. 237 test molecules give a ±0.05 interval; the
  protocol's threshold is 0.02. A conclusive answer needs a larger evaluation set, which means
  the full-dataset descriptor run (now projected at **21.4 core-hours**, revised down from 28 on
  this larger sample).
- It does say the cheap version of the hypothesis is dead: single-point GFN2 descriptors on
  MMFF geometries, summarized over three conformers, add nothing to 11 classical descriptors
  that an equal number of extra classical columns would not add either. The dimension control
  is the sharper way to say this: 21 more classical descriptors move test AUROC to 0.747 and 21
  QM columns move it to 0.752, and the interval between those two spans zero.
- The literature audit predicted this (no published controlled ablation shows a gain), and the
  pilot's conformer-dependence finding gives a mechanism: the gap moves >0.1 eV with conformer
  choice for two-thirds of molecules, so a three-conformer summary may be too noisy to carry
  signal at this sample size.

## Cost

Descriptors: 2,407 molecules submitted, **7,084 calculations run and 7,047 returning a usable
result**, 39 min wall at 6 workers = **3.9 core-hours** (inside the ~6 authorized). The 2,370
figure above is the matched complete-case cohort, not the number computed. Benchmark: 248 s
after the control was widened to 32 columns, from 106 s before. xTB median 0.244 s per
calculation.


## Correction to the first version of this result (2026-12-16)

The `classical+extra` control in the run first committed here was not a control. It added three
columns (`n_heavy`, `n_rot`, `mw`) that are renamed copies of three descriptors already in the
classical block, where the protocol calls for as many extra columns as there are QM ones. A
duplicate column cannot change a tree model's splits, so `classical+extra` scored
*bit-identically* to `classical` - 0.7574451410658307 against 0.7574451410658307 - and the
control's delta was simply the primary comparison restated.

`build_blocks` now refuses a short or overlapping extra block, `assert_distinct` refuses one
that duplicates a classical column by value, and the script computes 21 genuinely distinct 2D
descriptors for the purpose. Re-running the benchmark changed **one row per model and nothing
else**: the primary comparison, the size control, the negative control and `qm_only` are all
bit-identical to the first run. The hgb control delta moved from -0.0054 to +0.0056.

Worth recording why this survived its tests: a test did assert that the control and the QM
block have the same width, but on a fixture supplying two extra columns against two QM ones.
The invariant held on the fixture and failed in the real run at 3 against 21.
