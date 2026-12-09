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
