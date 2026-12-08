# Prototypes

`herg_baseline.py` is the starter prototype this benchmark grew from, imported unchanged on
2026-12-08. It canonicalizes SMILES, computes Morgan fingerprints and Murcko scaffolds, and
compares a logistic-regression baseline on one random vs one scaffold split. It has no results.

The maintained pipeline in `src/hergbench/` replaces it with full standardization, audited
deduplication, versioned multi-seed splits, more models and tests. The prototype is kept for
reference only.
