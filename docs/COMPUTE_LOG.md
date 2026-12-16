# Compute log

Authorized for this session: <= 30 minutes elapsed compute and <= 60 aggregate CPU-core minutes,
CPU only, no large downloads, no system-wide installs.

| step | wall clock | threads | approx. core-minutes | notes |
|---|---|---|---|---|
| `pytest -q` (61 tests) | 35 s | 1 | 0.6 | offline, no network |
| Artifact verification reads (M1-M3b summaries, per-run metrics) | ~10 s | 1 | 0.2 | pandas reads only |
| Scaffold stereochemistry audit (RDKit over 3,196 molecules) | 5.9 s | 1 | 0.1 | `MurckoScaffold` + `MolToSmiles` |
| xtb install (micromamba, conda-forge, local prefix) | ~45 s | 1 | 0.8 | 87 MB env, no system-wide install |
| WSL venv for the pilot (pip: rdkit, pandas, numpy, pyyaml) | ~70 s | 1 | 1.2 | 269 MB, under the 250 MB *download* cap (wheels ~110 MB) |
| xtb smoke test (water) | 0.03 s | 1 | 0.001 | fixture for the parser tests |
| M6 pilot, first run (20 molecules, 58 calculations) | 157 s | 1 | 2.6 | found the LUMO-format parse failure |
| M6 pilot, rerun after parser fix | 146 s | 1 | 2.4 | 100% coverage |
| test suite reruns (3x, 108 tests) | ~105 s | 1 | 1.8 | |
| **Subtotal, M5 + first pilot** | **~8.7 min** | - | **~9.7** | inside the original caps |
| *Authorized follow-up: determinism check + 200-molecule expansion (~1 core-hour)* | | | | |
| M6b expansion, 200 molecules / 592 calculations, incl. the 10-molecule repeat | 270 s wall | 6 | **25.9** | 123 MB peak RSS; each xtb process 1 thread |
| test suite reruns (3x, 129 tests) | ~110 s | 1 | 1.8 | |
| **Total measured** | **~15 min wall** | - | **~37.4 core-min** | inside the follow-up authorization |

Child processes: one `micromamba` install, one `pip` install, and 116 `xtb` processes across
the two pilot runs, each pinned to `OMP_NUM_THREADS=1`. Peak RSS of the pilot was 127 MB.
Downloads: the xtb conda package and four Python wheels, together well under the 250 MB cap.
Installation was into local prefixes inside WSL (`~/githero/herg/`), never system-wide.

**Projected cost of the full-dataset run, which is NOT authorized and was not started:**
measured again at 10x the cohort size - **~3.4 core-hours of xTB plus ~24.9 of conformer
generation = ~28 core-hours** for 13,136 molecules at 3 conformers each. xTB is 12% of it.
