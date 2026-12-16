# Decision log

| date | decision | reason | reversible? |
|---|---|---|---|
| 2026-12-16 | Work on branch `research/m5-protocol`, not `main` | Preserves the published M1-M4 history and lets the protocol be reviewed before any new evaluation | yes |
| 2026-12-16 | Verify published numbers from stored artifacts rather than re-running M1-M3b | Full reproduction exceeds the authorized compute budget; artifact + test-suite verification is what the budget affords | yes - full rerun remains possible |
| 2026-12-16 | Scope the scaffold-leakage finding to **stereo-aware** scaffold keys | Measured: `MolToSmiles` default keeps chirality; 24.3% of molecules have stereo-bearing scaffolds, 212 flat scaffolds split across stereo-distinct strings | n/a (a correction) |
| 2026-12-16 | Narrow the research question to a prespecified QM **ablation**, not "QM improves hERG prediction" | Literature audit §2-§3: QM descriptors for hERG already exist; what is missing is a controlled, size-matched ablation under shift | yes |
| 2026-12-16 | Set the meaningful effect at 0.02 AUROC before any new run | Just under 2x the existing seed SD (0.0116) and half the gap between the two best current models | frozen - amendments appended only |
| 2026-12-16 | Treat existing test partitions as retrospective benchmarks | They have been scored and published; confirmatory claims need an external cohort | n/a |
| 2026-12-16 | Run the pilot inside WSL rather than invoking xtb across the Windows boundary | xtb has no Windows build; a single-sided run keeps paths, threads and timings coherent | yes |
| 2026-12-16 | GFN2 **single points on MMFF94s geometries**, not xtb optimization | Optimization would roughly triple cost for a feature set whose value is unproven; `--opt` is implemented and can be switched on | yes |
| 2026-12-16 | Parse failures must be loud; no feature is produced from a partial run | The LUMO occupation-column variant would otherwise have produced silently wrong descriptors for an unknown fraction of molecules | n/a |
| 2026-12-16 | Keep the 24.4 D zwitterion rather than filtering "implausible" dipoles | It is correct chemistry (phosphate + quaternary ammonium); a plausibility filter would have deleted real signal | yes |
| 2026-12-16 | Flag dipole as unusable for net-charged species until an origin convention is fixed | The dipole of a charged system is origin-dependent, so that column is not well defined for ions | open item |
