# M6: QM feasibility pilot

**Engineering feasibility only.** No model was fitted, no label was read, and nothing here is
evidence about the research question. 20 molecules, 58 GFN2-xTB calculations.

## Setup

| piece | value |
|---|---|
| xTB | **6.8.0** (conda-forge, installed into a local prefix inside WSL; nothing system-wide) |
| Hamiltonian | GFN2, single point, **gas phase** (no ALPB) |
| geometries | RDKit ETKDGv3, explicit H, seeded (`0xC0FFEE`), MMFF94s optimization, 0.5 Å RMSD pruning |
| conformers | 5 generated per molecule, lowest-energy **3** sent to xTB |
| threads | 1 per calculation, set explicitly so timings mean something |
| cohort | 20 molecules, deterministic and **label-blind**, from `group_s0` **train** only, 6-49 heavy atoms (median 31.5), 0-20 rotatable bonds (median 6), including 1 formally charged molecule |

Single points on force-field geometries is a deliberate protocol choice: xTB geometry
optimization would roughly triple the cost for a feature set whose value is unproven. It is
recorded as a protocol, not a default, and `--opt` is supported in the adapter.

## Coverage

**58 of 58 calculations succeeded (100%)** after the parser fix below. 20 of 20 molecules
embedded; no UFF fallback was needed (MMFF94s parameterized all 20). Failure strata are
reported by status code, and no failure is ever dropped from the coverage table.

One real failure was found and fixed on the way, which is what the pilot was for:

- **Two calculations on one molecule (M02373) parsed as `unparseable`, not as success.** The
  cause was a format variation in xTB's orbital table: the LUMO row sometimes carries an
  explicit `0.0000` occupation column and sometimes omits it, and the first parser expected
  exactly two floats. The parser *failed loudly* rather than returning a wrong number, which
  is the behaviour the validation was written for. Both forms are now parsed and both are
  pinned by tests.

Validation that runs on every result: partial charges must sum to the molecule's formal
charge (±0.05), the reported gap must equal LUMO − HOMO (±0.01 eV), and the log must carry a
normal-termination line. The last check caught a second latent bug: xTB writes
`abnormal termination of xtb` on failure, which contains `normal termination of xtb` as a
substring, so the original regex would have scored every failed run as a success.

**MMFF convergence:** 9 of 92 minimizations (9.8%, affecting 4 of 20 molecules) hit the
500-iteration cap. These are recorded per conformer, not silently accepted as minima.

## Timing, and where the cost actually is

| quantity | measured |
|---|---|
| xTB per calculation | median **0.116 s**, p90 0.158 s, max 0.385 s |
| xTB total | 7.7 s for 58 calculations - **5.5%** of the run |
| conformer generation + I/O | 131.4 s - **94.5%**, i.e. **6.6 s per molecule** |
| whole pilot | 145.7 s wall, 1 core, 127 MB peak RSS |

**The projection that matters is not the one about quantum chemistry.** For all 13,136
molecules at 3 conformers each:

- xTB: ~**1.4 core-hours**;
- conformer generation: ~**24 core-hours**;
- total: ~**25 core-hours**, which is far beyond the 30-minute session authorization and needs
  its own approval, parallelism and resumability.

The semiempirical calculation is cheap; the classical 3D embedding is the bottleneck. Any plan
that budgets for "the QM step" and ignores conformer generation is budgeting for 6% of the job.

## What the descriptors look like

Plausible and in-range for GFN2, with two chemistry notes that bear on the feature design:

- HOMO-LUMO gap 0.79-5.47 eV (median 2.62). GFN2 gaps are tight-binding eigenvalue gaps and
  systematically smaller than experimental optical gaps; they are used here as *descriptors*,
  and no physical gap claim is made from them.
- Dipole 0.0-24.4 D. The 24.4 D outlier is **correct chemistry, not an artifact**: the
  molecule is a zwitterion (`...OP(=O)([O-])OC1CC[N+](C)(C)CC1`) - formally neutral, with a
  phosphate anion and a quaternary ammonium at opposite ends. A validation rule that rejected
  "implausibly large" dipoles would have thrown away a real signal.
- **Dipole is origin-dependent for a net-charged species.** The one cation in the cohort has a
  well-defined-looking dipole (2.0-7.1 D across conformers) that is in fact a function of where
  the origin sits. Before any benchmark uses dipole, charged molecules must either be excluded
  from that column or have an origin convention fixed and stated. Logged as a protocol gap.

## Conformer dependence: the single-conformer feature is noisy

Across the 3 conformers per molecule:

- gap: ensemble SD **0.104 eV** on average, up to **0.485 eV**;
- dipole: ensemble SD **1.50 D** on average, up to **3.62 D**;
- **13 of 20 molecules** change their gap by more than 0.1 eV depending on which conformer is
  used.

So "QM descriptor" is not a single number per molecule. A single-conformer feature carries
conformational noise of the same order as the differences between molecules, which is a
concrete argument for the ensemble mean/SD/range columns the feature module produces - and a
warning that a 1-conformer-vs-ensemble comparison is not cosmetic.

## Acceptance against the prespecified criteria

| criterion | target | measured | met? |
|---|---|---|---|
| valid calculations on supported molecules | ≥ 90% | **100%** (58/58) | yes |
| explicit failure strata | required | by status code, in `qm_records.csv` | yes |
| reproducibility on a repeated subset | required | **not yet run** - the rerun after the parser fix used the same seeds but is not a formal repeat-determinism check | **no** |
| plausible units and chemistry | required | eV / Debye / hartree checked; charge sums verified; zwitterion explained | yes |
| median and p90 runtime, full-dataset projection | required | above | yes |

**One criterion is unmet**, and it is deliberately not papered over: a formal
repeat-determinism check (same molecules, fresh working directories, compare descriptor values
bit-for-bit) has not been run. Until it has, nothing here should be treated as proof that the
pipeline is deterministic end to end.

## What this does and does not authorize

It authorizes asking for the next step. It does **not** authorize M7: no features have been
joined to labels, no cohort has been matched, and the 25 core-hour full-dataset projection has
not been approved.

---

# M6b: 200-molecule expansion and the repeat-determinism check

Authorized follow-up to the 20-molecule pilot. Same protocol, same label-blind training-only
cohort rule, 200 molecules, 6 worker processes with each xTB pinned to one thread.
`results/m6_expansion/`.

## Coverage: 591 of 592 calculations (99.8%)

| stratum | count |
|---|---|
| `ok` | 591 |
| `embed_failed` | 1 |

The single failure is a **coverage fact, not an error to hide**: `M12720`
(`O=c1ccc2ncc(F)c3c2n1C[C@@]3(O)C[C@]12CC[C@@](NCc3cc4c(cn3)OCS4)(CC1)CO2`) is a bridged
spiro system with four stereocentres that ETKDGv3 could not embed at all, so it has no
geometry and therefore no QM descriptor. Molecules like it will be systematically missing from
any QM feature block, which is exactly why M7 specifies a matched complete-case cohort and a
failure-only control rather than quietly dropping them.

- 199 of 200 molecules embedded; **951 conformers** generated, all parameterized by MMFF94s
  (**zero UFF fallbacks**).
- 194 molecules contributed 3 conformers, 4 contributed 2, 1 contributed 1 (RMSD pruning).
- MMFF minimization hit the 500-iteration cap for **35 of 951 conformers (3.7%)**, affecting
  24 molecules. Recorded per conformer, not silently treated as converged.

## Repeat determinism: the criterion is now met

The first 10 molecules were re-run in **fresh working directories** and their descriptor
tables compared across all 21 ensemble columns:

- **max absolute difference 0.0**, 0 mismatched cells - **bit-identical**.

Recorded in `results/m6_expansion/determinism.json`. Two caveats stated plainly:

1. The `determinism` block *inside* `m6_summary.json` was written by the pre-fix caller, which
   compared the 10-molecule repeat against all 199 rows and so listed 189 molecules as
   "only_in_first". That is a **subset artefact of the caller**, not a reproducibility failure;
   the caller now slices to the repeated ids, and `determinism.json` holds the corrected
   comparison. The stale block is left in place rather than edited, so the history is visible.
2. `compare_runs` treats a molecule present in one table and absent from the other as a
   failure. That is the right contract - a run that silently loses molecules is not
   reproducible - and it is what surfaced the caller's mistake.

## Timing at realistic molecule sizes

The expansion cohort is larger than the pilot's (11-50 heavy atoms, median 32), and these
timings include six-way contention, so they are an **upper bound** per calculation:

| heavy atoms | n | median s | max s |
|---|---|---|---|
| 11-27 | 160 | 0.211 | 0.465 |
| 27-32 | 155 | 0.270 | 0.711 |
| 32-35 | 129 | 0.333 | 0.625 |
| 35-50 | 147 | 0.418 | 0.954 |

Overall: xTB median **0.306 s**, p90 0.478 s, max 0.954 s; 188 s of xTB across 259 s wall and
1,553 core-seconds.

**Revised full-dataset projection** (13,136 molecules, 3 conformers each, 39,408 calculations):

| stage | core-hours |
|---|---|
| xTB | **3.4** |
| conformer generation + I/O | **24.9** |
| **total** | **~28** |

The pilot's 25 core-hour estimate holds at 10x the cohort size, and the split is unchanged:
**xTB is 12% of the cost, conformer generation is 88%.** Any speed-up effort belongs in the
embedding stage, not the quantum chemistry.

## Conformer dependence, at scale

The small pilot's warning survives the larger cohort:

- gap: ensemble SD **0.085 eV** mean, up to 0.485 eV;
- dipole: ensemble SD **1.09 D** mean, up to 3.41 D;
- **134 of 199 molecules (67%)** change their gap by more than 0.1 eV depending on which
  conformer is used, against a between-molecule gap range of 0.02-5.38 eV.

A single-conformer QM descriptor therefore carries conformational noise comparable to a
meaningful fraction of the between-molecule signal. The ensemble mean/SD/range columns are not
a refinement; on this evidence they are the minimum defensible representation, and the
"1 conformer vs ensemble" arm of M7 is a real comparison rather than a formality.

## Acceptance, restated

| criterion | target | measured | met? |
|---|---|---|---|
| valid calculations on supported molecules | ≥ 90% | **99.8%** (591/592) | yes |
| explicit failure strata | required | 1 `embed_failed`, characterized above | yes |
| **reproducibility on a repeated subset** | required | **bit-identical, 10 molecules × 21 columns** | **yes** |
| plausible units and chemistry | required | checked; charge sums verified | yes |
| runtime and full-dataset projection | required | ~28 core-hours, 88% of it conformer generation | yes |

**All five pilot acceptance criteria are now met.** That authorizes asking for the full run;
it does not authorize M7, and no feature has been joined to a label.
