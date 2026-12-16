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

**Next (one authorization request)**
- Run the repeat-determinism check and a ~200-molecule expansion to firm up the coverage and
  timing estimate across the size range, then decide whether the ~25 core-hour full run is
  worth requesting. Nothing touching labels or test partitions until that is approved.
