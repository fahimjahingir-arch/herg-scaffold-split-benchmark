import numpy as np
import pytest

from hergbench.features import ACYCLIC, descriptors, max_tanimoto_to_reference, morgan_fps, scaffold


def test_scaffold_strips_side_chains():
    # ethylbenzene and toluene share the benzene scaffold
    assert scaffold("CCc1ccccc1") == scaffold("Cc1ccccc1") == "c1ccccc1"


def test_acyclic_scaffold_is_explicit():
    assert scaffold("CCCCN") == ACYCLIC


def test_generic_scaffold_merges_heteroatom_variants():
    assert scaffold("c1ccncc1", generic=True) == scaffold("c1ccccc1", generic=True)


def test_fingerprints_and_self_similarity():
    X, bvs = morgan_fps(["CCO", "c1ccccc1O"], n_bits=1024)
    assert X.shape == (2, 1024) and X.dtype == np.uint8 and X.sum() > 0
    sims = max_tanimoto_to_reference(bvs, bvs)
    np.testing.assert_allclose(sims, 1.0)


def test_descriptors_known_values():
    d = descriptors(["CCN(CC)CC"]).iloc[0]  # triethylamine
    assert d["hbd"] == 0 and d["rings"] == 0 and d["basic_amines"] == 1
    assert d["mol_wt"] == pytest.approx(101.19, abs=0.01)
    amide = descriptors(["CC(=O)N(C)C"]).iloc[0]
    assert amide["basic_amines"] == 0  # amide N is not basic


def test_flat_smiles_merges_stereoisomers():
    from hergbench.features import flat_smiles

    assert flat_smiles("C[C@H](N)O") == flat_smiles("C[C@@H](N)O") == "CC(N)O"
    assert flat_smiles("C/C=C/C") == flat_smiles(r"C/C=C\C")
    assert flat_smiles("CCO") != flat_smiles("CCN")


def test_neighbour_profile_counts_and_max_agree_with_bulk_similarity():
    from hergbench.features import neighbour_profile

    # three close analogues of toluene plus one unrelated molecule
    ref = ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1", "O=C(O)CCCCCCN"]
    _, bvs_ref = morgan_fps(ref, n_bits=1024)
    _, bvs_q = morgan_fps(["Cc1ccccc1", "O=C(O)CCCCCCN"], n_bits=1024)
    mx, counts = neighbour_profile(bvs_q, bvs_ref, thresholds=(0.2, 0.5, 0.99))
    # each query is itself in the reference set, so its max similarity is exactly 1
    np.testing.assert_allclose(mx, 1.0)
    assert counts.shape == (2, 3)
    # counts are monotonically non-increasing in the threshold
    assert np.all(np.diff(counts, axis=1) <= 0)
    assert counts[0, 2] == 1 and counts[1, 2] == 1          # only the molecule itself at >= 0.99
    assert counts[0, 0] > counts[1, 0]                       # toluene has analogues, the acid none


def test_neighbour_profile_distinguishes_equal_max_similarity():
    """Two queries with the same nearest neighbour but different neighbourhood density.

    This is the whole point of the M3b covariate: max 1-NN similarity cannot tell these apart.
    """
    from hergbench.features import neighbour_profile

    series = ["Cc1ccccc1", "CCc1ccccc1", "CCCc1ccccc1", "CCCCc1ccccc1"]
    _, ref_dense = morgan_fps(series, n_bits=1024)
    _, ref_sparse = morgan_fps(series[:1] + ["O=C(O)CCCCCCN", "NCCS", "OCCCCO"], n_bits=1024)
    _, q = morgan_fps(["Cc1ccccc1"], n_bits=1024)
    mx_d, c_d = neighbour_profile(q, ref_dense, thresholds=(0.3,))
    mx_s, c_s = neighbour_profile(q, ref_sparse, thresholds=(0.3,))
    assert mx_d[0] == pytest.approx(mx_s[0])                 # identical max similarity
    assert c_d[0, 0] > c_s[0, 0]                             # different density
