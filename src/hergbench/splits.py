"""Random vs scaffold-disjoint train/validation/test splits with integrity checks.

- ``random_split``: stratified by label.
- ``scaffold_split``: whole scaffold groups are shuffled (seeded) and assigned greedily until each
  partition reaches its molecule quota, so no scaffold appears in two partitions.
- ``scaffold_split_largest_first``: the deterministic variant used by many benchmarks (largest
  groups to train first); it puts the rarest scaffolds in test, i.e. a harder, seed-free split.

Scaffold identity alone is not a leak-free grouping key. Bemis-Murcko scaffolds keep
stereochemistry, so R/S and E/Z variants of one compound get different scaffolds and can land on
opposite sides of a split, while ECFP fingerprints ignore stereochemistry entirely and see them as
identical. ``merge_keys`` fixes this by taking the transitive closure over several keys at once
(scaffold and flat SMILES), so any chain of molecules linked by either relation stays together.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PARTS = ("train", "valid", "test")


def merge_keys(*key_columns) -> np.ndarray:
    """Transitive closure of several grouping keys (union-find).

    Two molecules share a group if they agree on *any* key column, and grouping is transitive:
    if A and B share a scaffold and B and C are stereoisomers, all three stay together. Returns
    deterministic labels ``G00000...`` numbered by first appearance, so the result does not depend
    on dict ordering or input shuffling.
    """
    columns = [np.asarray(c, dtype=object) for c in key_columns]
    if not columns:
        raise ValueError("at least one key column is required")
    n = len(columns[0])
    if any(len(c) != n for c in columns):
        raise ValueError("all key columns must have the same length")

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    for col, values in enumerate(columns):
        first_seen: dict = {}
        for i, v in enumerate(values):
            key = (col, v)
            if key in first_seen:
                union(first_seen[key], i)
            else:
                first_seen[key] = i

    labels, out = {}, np.empty(n, dtype=object)
    for i in range(n):
        root = find(i)
        if root not in labels:
            labels[root] = f"G{len(labels):05d}"
        out[i] = labels[root]
    return out


def random_split(labels, seed: int, frac=(0.8, 0.1, 0.1)) -> np.ndarray:
    labels = np.asarray(labels)
    idx = np.arange(len(labels))
    tr, rest = train_test_split(idx, train_size=frac[0], random_state=seed, stratify=labels)
    va, te = train_test_split(rest, train_size=frac[1] / (frac[1] + frac[2]), random_state=seed,
                              stratify=labels[rest])
    out = np.empty(len(labels), dtype=object)
    out[tr], out[va], out[te] = "train", "valid", "test"
    return out


def _assign_groups(order, sizes: pd.Series, n: int, frac) -> dict:
    quota = {"train": frac[0] * n, "valid": frac[1] * n}
    filled = {"train": 0, "valid": 0}
    assign = {}
    for g in order:
        if filled["train"] + sizes[g] <= quota["train"] or filled["train"] == 0:
            part = "train"
        elif filled["valid"] + sizes[g] <= quota["valid"]:
            part = "valid"
        else:
            part = "test"
        assign[g] = part
        if part in filled:
            filled[part] += sizes[g]
    return assign


def scaffold_split(groups, seed: int, frac=(0.8, 0.1, 0.1)) -> np.ndarray:
    groups = pd.Series(np.asarray(groups))
    sizes = groups.value_counts()
    rng = np.random.default_rng(seed)
    order = list(sizes.index[rng.permutation(len(sizes))])
    assign = _assign_groups(order, sizes, len(groups), frac)
    return groups.map(assign).to_numpy(dtype=object)


def scaffold_split_largest_first(groups, frac=(0.8, 0.1, 0.1)) -> np.ndarray:
    groups = pd.Series(np.asarray(groups))
    sizes = groups.value_counts()
    # sort by size desc, then name for determinism
    order = sorted(sizes.index, key=lambda g: (-sizes[g], str(g)))
    assign = _assign_groups(order, sizes, len(groups), frac)
    return groups.map(assign).to_numpy(dtype=object)


def check_split(split, groups=None) -> dict:
    """Integrity: every item assigned to exactly one known partition; optional group disjointness."""
    split = np.asarray(split, dtype=object)
    if not set(split) <= set(PARTS):
        raise ValueError(f"unknown partition labels: {set(split) - set(PARTS)}")
    info = {p: int((split == p).sum()) for p in PARTS}
    if groups is not None:
        groups = np.asarray(groups)
        sets = {p: set(groups[split == p]) for p in PARTS}
        info["group_overlap"] = {f"{a}-{b}": len(sets[a] & sets[b])
                                 for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]}
    return info
