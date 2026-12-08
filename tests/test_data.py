import pytest

from hergbench.data import fetch, load_raw, sha256


def test_checksum_mismatch_fails(tmp_path):
    f = tmp_path / "x.tab"
    f.write_text("Drug_ID\tDrug\tY\n0\tCCO\t1\n")
    spec = {"filename": "x.tab", "url": "unused", "sha256": "0" * 64}
    with pytest.raises(ValueError, match="checksum"):
        fetch(tmp_path, spec)
    spec["sha256"] = sha256(f)
    assert fetch(tmp_path, spec) == f


def test_load_raw_validates_labels(tmp_path):
    f = tmp_path / "x.tab"
    f.write_text("Drug_ID\tDrug\tY\n0\tCCO\t1\n1\tCCN\t2\n")
    with pytest.raises(ValueError):
        load_raw(f)
