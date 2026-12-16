# Compute log

Authorized for this session: <= 30 minutes elapsed compute and <= 60 aggregate CPU-core minutes,
CPU only, no large downloads, no system-wide installs.

| step | wall clock | threads | approx. core-minutes | notes |
|---|---|---|---|---|
| `pytest -q` (61 tests) | 35 s | 1 | 0.6 | offline, no network |
| Artifact verification reads (M1-M3b summaries, per-run metrics) | ~10 s | 1 | 0.2 | pandas reads only |
| Scaffold stereochemistry audit (RDKit over 3,196 molecules) | 5.9 s | 1 | 0.1 | `MurckoScaffold` + `MolToSmiles` |
| **Total measured** | **~51 s** | - | **~0.9** | well inside both caps |

No child processes were launched beyond the Python interpreter above. No downloads. No
installation of any kind. **No xTB or conformer computation was run** - the M6 pilot did not
start, so none of its budget was consumed.
