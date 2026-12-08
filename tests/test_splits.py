import numpy as np
import pytest

from hergbench.splits import (check_split, merge_keys, random_split, scaffold_split,
                               scaffold_split_largest_first)


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"s{i}" for i in range(60)], rng.integers(1, 30, size=60))
    labels = rng.integers(0, 2, size=len(groups))
    return groups, labels


def test_random_split_partition_and_stratification(toy):
    groups, labels = toy
    s = random_split(labels, seed=0)
    info = check_split(s)
    assert sum(info[p] for p in ("train", "valid", "test")) == len(labels)
    assert abs(info["train"] / len(labels) - 0.8) < 0.02
    for p in ("train", "test"):
        assert abs(labels[s == p].mean() - labels.mean()) < 0.06


def test_scaffold_split_is_group_disjoint(toy):
    groups, _ = toy
    for seed in range(5):
        info = check_split(scaffold_split(groups, seed), groups)
        assert all(v == 0 for v in info["group_overlap"].values())
        assert info["test"] > 0 and info["valid"] > 0


def test_scaffold_split_seeds_differ_and_repeat(toy):
    groups, _ = toy
    a, b, a2 = scaffold_split(groups, 0), scaffold_split(groups, 1), scaffold_split(groups, 0)
    assert (a == a2).all() and (a != b).any()


def test_largest_first_puts_biggest_group_in_train(toy):
    groups, _ = toy
    s = scaffold_split_largest_first(groups)
    values, counts = np.unique(groups, return_counts=True)
    assert set(s[groups == values[counts.argmax()]]) == {"train"}
    assert all(v == 0 for v in check_split(s, groups)["group_overlap"].values())


def test_check_split_rejects_unknown_labels():
    with pytest.raises(ValueError):
        check_split(np.array(["train", "holdout"], dtype=object))


def test_merge_keys_transitive_closure():
    # A,B share a scaffold; B,C are stereoisomers (same flat SMILES) -> all three in one group.
    scaffolds = ["s1", "s1", "s2", "s3"]
    flat = ["f1", "f2", "f2", "f3"]
    g = merge_keys(scaffolds, flat)
    assert g[0] == g[1] == g[2]
    assert g[3] != g[0]


def test_merge_keys_is_deterministic_and_labels_by_first_appearance():
    g = merge_keys(["b", "a", "b"], ["x", "y", "z"])
    assert list(g) == ["G00000", "G00001", "G00000"]
    assert list(merge_keys(["b", "a", "b"], ["x", "y", "z"])) == list(g)


def test_merge_keys_single_column_matches_input_grouping():
    g = merge_keys(["s1", "s2", "s1"])
    assert g[0] == g[2] and g[0] != g[1]


def test_merge_keys_validates_shapes():
    with pytest.raises(ValueError):
        merge_keys(["a", "b"], ["x"])
    with pytest.raises(ValueError):
        merge_keys()


def test_stereoisomers_never_straddle_a_scaffold_split():
    # 40 scaffolds, each with a stereo pair whose two members get *different* scaffolds
    scaffolds = [f"s{i}" for i in range(80)]
    flat = [f"f{i // 2}" for i in range(80)]
    groups = merge_keys(scaffolds, flat)
    for seed in range(5):
        sp = scaffold_split(groups, seed)
        for i in range(0, 80, 2):
            assert sp[i] == sp[i + 1]
