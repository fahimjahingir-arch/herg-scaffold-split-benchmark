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

**Not done**
- **M6 QM feasibility pilot was not started.** No xTB availability check, no conformer
  generation, no `conformers.py` / `qm.py` / `qm_features.py`, no mocked adapter tests.
- No full re-run of M1-M3b (artifact-level verification only).
- `docs/MANUSCRIPT.md` not created - deliberately, since there are no new results to describe.

**Next**
- M6 step 1: detect whether GFN2-xTB is available (WSL is present on this machine and already
  has a micromamba installation from another project; `xtb` is on conda-forge). If it is not
  available, implement the adapter plus mocked tests and stop before claiming any QM result.
