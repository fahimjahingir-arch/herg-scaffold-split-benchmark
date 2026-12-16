# Progress

## 2026-12-16 - M5 (audit, literature, protocol)

**Done**
- Repository audit at `a212743` against stored artifacts: every headline number in the README
  reproduces (`docs/AUDIT_M5.md`). 61 tests pass offline in 35 s.
- New measured finding: the repository's scaffold key is **stereo-aware**, which is *why*
  scaffold-only splits leak here (24.3% of molecules carry stereo-bearing scaffolds; 212 flat
  scaffolds are split across stereo-distinct strings; 225 groups span partitions under
  `scaffoldonly_s0`, 0 under `group_s0`). The leakage claim is now scoped to this
  implementation rather than to scaffold splits in general.
- Literature audit with per-source verification status and a novelty matrix
  (`docs/LITERATURE_AUDIT.md`). Outcome: QM descriptors for hERG are **not** new; the
  controlled, size-matched ablation under distribution shift is the only defensible
  contribution. The novel-tail inversion is corroboration of known behaviour (van Tilborg
  2022), not a discovery, and is underpowered at ~72 molecules per seed.
- Prespecified protocol frozen (`docs/RESEARCH_PROTOCOL.md`): primary question, primary metric,
  0.02 AUROC meaningful effect with justification, paired group-bootstrap inference, one
  primary comparison with everything else marked exploratory, negative controls, stopping rules.
- Tracking scaffolding: decisions, compute log, experiment registry.

**Also done (M6 feasibility pilot)**
- xTB **6.8.0** installed into a local prefix inside WSL and verified against a water
  calculation; `conformers.py`, `qm.py`, `qm_features.py` added with **47 new tests**
  (108 total, all passing, no chemistry tooling needed in CI).
- Pilot on 20 deterministic, label-blind training molecules: **58/58 calculations succeeded**
  after a parser fix; median **0.116 s** per calculation. Full report in `docs/M6_PILOT.md`.
- Two real defects found by the pilot and fixed: xTB's LUMO row sometimes carries an explicit
  `0.0000` occupation column (the first parser rejected it - loudly, not silently), and
  `abnormal termination of xtb` contains `normal termination of xtb` as a substring, so the
  original success check would have passed every failed run.
- **The cost is not the quantum chemistry**: xTB is 5.5% of the run, conformer generation is
  94.5%. Full dataset projects to ~1.4 + ~24 = **~25 core-hours**.
- **Conformer dependence is material**: gap moves >0.1 eV with conformer choice for 13 of 20
  molecules (ensemble SD 0.104 eV, max 0.485), so a single-conformer descriptor is noisy.

**Not done**
- No full re-run of M1-M3b (artifact-level verification only).
- **M7 not started**: no features joined to labels, no matched cohorts, no model fitted.
- **Repeat-determinism check not run** - the one prespecified pilot acceptance criterion left
  unmet, stated as unmet in `docs/M6_PILOT.md` rather than waived.
- Dipole for net-charged species has no origin convention yet; unusable as a feature until it
  does.
- `docs/MANUSCRIPT.md` not created - deliberately, since there are no new results to describe.

## 2026-12-16 (later) - M6b expansion, authorized

**Done**
- `pilot.py` extracted as a library (cohort rule, per-molecule job, determinism comparison)
  with bounded process-level parallelism; **21 more tests** (129 total, all passing).
- 200-molecule expansion: **591/592 calculations (99.8%)**. The one failure is a bridged spiro
  molecule ETKDGv3 cannot embed - a coverage stratum, documented, not dropped quietly.
- **Repeat-determinism criterion met**: 10 molecules re-run in fresh directories are
  **bit-identical** across 21 descriptor columns (max difference 0.0).
- Two more defects found and fixed: `compare_runs` treated a value that was NaN in exactly one
  run as agreement (`NaN > tol` is False), and the caller compared a 10-molecule repeat against
  all 199 rows, reporting 189 molecules as missing.
- Revised projection: **~28 core-hours** for the full dataset, **88% of it conformer
  generation**, 12% xTB.
- Conformer dependence confirmed at scale: **134 of 199 molecules (67%)** move their gap by
  >0.1 eV with conformer choice.

**Still not done**
- M7 remains unstarted: no feature joined to a label, no cohort matched, no model fitted.
- The full-dataset run (~28 core-hours) is projected but **not authorized and not started**.
- Dipole still has no origin convention for net-charged species (3 in this cohort).

**Next (one authorization request)**
- Approve the ~28 core-hour full-dataset descriptor run - resumable, bounded parallelism,
  cached by structure+geometry+settings - or instead approve a cheaper M7 pilot on a
  frozen subset. Nothing touching labels or test partitions until that choice is made.
