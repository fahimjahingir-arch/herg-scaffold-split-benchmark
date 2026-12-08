import numpy as np
import pytest

from hergbench.splits import check_split, random_split, scaffold_split, scaffold_split_largest_first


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
