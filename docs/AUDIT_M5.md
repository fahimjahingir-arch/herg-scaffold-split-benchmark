# M5 audit: what the repository actually contains, verified

Audited at commit `a212743`, working tree clean, on Windows 11 (26200) with Python 3.13.7,
RDKit 2026.9.3, scikit-learn 1.9.1, numpy 2.5.5, pandas 3.1.2. The 61 existing tests pass in
35 s. Nothing in this document changes a historical result; where the audit disagrees with the
README it says so explicitly.

## 1. Do the published numbers reproduce from the stored artifacts?

Read back from `results/`, not retyped from the README:

| claim (README) | artifact | value found | verdict |
|---|---|---|---|
| 13,136 molecules, 5,982 groups | `results/m1/m1_summary.json` | 13,136 unique molecules; 5,982 groups | matches |
| RF/ECFP4 random AUROC 0.923 ± 0.013 | `results/m2/summary_by_split_type.csv` | 0.9231 ± 0.0130 | matches |
| RF/ECFP4 group-disjoint 0.847 ± 0.012 | same | 0.8467 ± 0.0116 | matches |
| rare-scaffold split 0.815 | `results/m2/per_run_metrics.csv` | `group_largest_first` RF 0.8146 | matches; **single deterministic split, 1 seed, no uncertainty** |
| novel tail RF 0.613 ± 0.073 | `results/m3/auroc_by_similarity_bucket.csv` | 0.6131 ± 0.0725 | matches |
| novel tail LR/descriptors 0.694 ± 0.052 | same | 0.6936 ± 0.0515 | matches |
| ~72 novel-tail molecules per seed | same | 361 rows pooled over 5 seeds = 72.2/seed | matches |

Full end-to-end reruns of M1-M3b were **not** performed in this session (out of the compute
budget); the above is artifact-level verification plus the offline test suite.

## 2. Curation audit

From `src/hergbench/curate.py` and `results/m1/m1_summary.json`:

| aspect | what the code does | status |
|---|---|---|
| parsing | unparsable SMILES dropped with reason codes | 0 failures recorded on this input |
| salts / solvents | `LargestFragmentChooser(preferOrganic=True)` | applied; 845 of 13,445 input SMILES changed by standardization |
| charges | `rdMolStandardize.Uncharger` | applied - **neutralized form only**; no protonation-state modelling |
| molecule key | canonical **isomeric** SMILES | stereoisomers kept distinct |
| duplicates | identical key + identical label merged | 277 merged |
| label conflicts | keys with disagreeing labels dropped entirely | 16 keys / 32 rows dropped |
| stereo collapse | counted, not merged | 1,770 flat-SMILES groups contain >1 stereoisomer; 66 of them disagree on label |
| tautomers | **not canonicalized** | documented limitation in the module docstring; unresolved |
| threshold | binary blockade, IC50 < 10 µM = 1 | inherited from TDC `hERG_Karim`, not re-derived here |
| assay provenance | not tracked per molecule | **gap**: the Karim set pools BindingDB, ChEMBL and literature sources; per-source assay conditions are not recorded in this repository |

Label balance after curation is 6,570 positive / 6,566 negative - near-perfect balance, which is
a property of the Karim curation, not of hERG chemistry, and should be stated wherever
prevalence-sensitive metrics are reported.

## 3. The scaffold-leakage finding is implementation-specific, and this is why

The repository's grouping key is the transitive closure of Bemis-Murcko scaffold **and** flat
(stereo-free) SMILES, which absorbs 740 scaffold groups and yields 5,982 groups. The README
motivates this by saying scaffold identity alone is not leak-free. The audit asked *why* that is
true here, since the answer determines how far the finding generalizes.

`features.scaffold()` calls `MurckoScaffold.GetScaffoldForMol(mol)` then `Chem.MolToSmiles(core)`
**without** `isomericSmiles=False`. RDKit's default is `isomericSmiles=True`, so the scaffold
strings in `data/splits/herg_karim_splits.csv` carry stereochemistry. Measured on the shipped
manifest:

- **3,196 of 13,136 molecules (24.3%)** have a scaffold string containing a stereo marker;
- those span **1,810 distinct stereo-bearing scaffolds**, which collapse to **1,575** flat ones;
- **212 flat scaffolds** are represented by more than one stereo-distinct scaffold string, so a
  scaffold-only split can place stereoisomers of one core on both sides of the boundary.

Partition isolation in the shipped manifest, counted as groups spanning more than one partition:

| split column | groups spanning >1 partition |
|---|---|
| `group_s0` (the leak-free key) | **0** |
| `scaffoldonly_s0` | 225 |
| `random_s0` | 1,078 |

So the finding is real and is now quantified at group level - but it is a statement about **a
stereo-aware scaffold key**. Implementations that compute Murcko scaffolds with chirality
removed (a common default elsewhere) would not produce *this* leak, though they remain exposed
to flat-duplicate and salt-form leakage. Any write-up must scope the claim this way rather than
asserting that scaffold splits in general leak for this reason.

## 4. Split-design observations

- `group`, `random`, `scaffoldonly` each have 5 seeds; `group_largest_first` has **1** and is
  deterministic by construction. Any comparison involving it carries no seed-level uncertainty,
  and the README's 0.815 should never be quoted with a +/- that does not exist.
- `_assign_groups` fills train, then valid, then test by quota, in a seeded shuffle order. Test
  prevalence consequently varies across seeds (group split: 0.493 ± 0.031), which the M1 audit
  does record. Prevalence drift between splits is a confound for AUPRC and for any
  threshold-dependent metric, less so for AUROC.
- Validation partitions are group-disjoint from test in the `group` splits (0 spanning groups),
  so model selection on validation is not leaking test groups.

## 5. Open gaps this audit will not resolve

1. **Tautomer handling** - absent. Whether tautomer canonicalization would merge further groups
   is unmeasured, and it would change the split manifest, so it belongs in a separately
   versioned sensitivity analysis, never in place of the frozen splits.
2. **Protonation** - everything is neutralized. For a target whose pharmacology is dominated by
   basic amines interacting with an aromatic cage, the neutral form is a modelling choice, not
   a physiological fact.
3. **Assay heterogeneity** - the binary label pools multiple assay types and laboratories with
   one 10 µM threshold. Label noise from this is not quantified anywhere in the repository.
4. **The published test partitions are now retrospective.** They have been scored and written
   up, so further work on them is benchmark development, not confirmatory evaluation.
