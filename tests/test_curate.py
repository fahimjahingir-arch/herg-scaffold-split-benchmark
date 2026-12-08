import pandas as pd
import pytest

from hergbench.curate import Standardizer, curate


@pytest.fixture(scope="module")
def std():
    return Standardizer()


def test_salt_stripped_and_canonical(std):
    smi, status = std("CCN.Cl")
    assert status == "ok" and smi == "CCN"


def test_charge_neutralized(std):
    smi, status = std("CC(=O)[O-].[Na+]")
    assert status == "ok" and smi == "CC(=O)O"


def test_invalid_smiles_flagged(std):
    assert std("C1CC(") == (None, "invalid_smiles")


def test_stereo_kept_distinct(std):
    a, _ = std("C[C@H](N)O")
    b, _ = std("C[C@@H](N)O")
    assert a != b


def test_curate_merges_duplicates_and_drops_conflicts():
    raw = pd.DataFrame({
        "source_id": ["0", "1", "2", "3", "4", "5"],
        # rows 0/1 are the same molecule (salt form) with the same label -> merged
        # rows 2/3 are the same molecule with different labels -> dropped
        "smiles": ["CCN", "CCN.Cl", "c1ccccc1O", "Oc1ccccc1", "not_a_smiles", "CCCC"],
        "label": [1, 1, 0, 1, 0, 0],
    })
    clean, audit = curate(raw)
    assert set(clean["smiles"]) == {"CCN", "CCCC"}
    assert audit["duplicate_rows_merged"] == 1
    assert audit["conflicting_label_keys_dropped"] == 1
    assert audit["rows_in_conflicting_keys"] == 2
    assert audit["failed_by_reason"] == {"invalid_smiles": 1}
    assert clean.loc[clean["smiles"] == "CCN", "source_ids"].item() == "0;1"
    assert clean["mol_id"].is_unique


def test_stereo_collapse_counted():
    raw = pd.DataFrame({"source_id": ["a", "b"], "smiles": ["C[C@H](N)O", "C[C@@H](N)O"], "label": [1, 0]})
    clean, audit = curate(raw)
    assert len(clean) == 2
    assert audit["stereo_collapsed_groups"] == 1
    assert audit["stereo_collapsed_groups_with_label_disagreement"] == 1
