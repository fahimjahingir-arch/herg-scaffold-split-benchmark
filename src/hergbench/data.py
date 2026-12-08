"""Provenance-tracked access to the TDC hERG_Karim dataset.

Karim A. et al. "CardioTox net: a robust predictor for hERG channel blockade based on deep
learning meta-feature ensembles." J Cheminform 13, 60 (2021). doi:10.1186/s13321-021-00541-z.
Distributed by Therapeutics Data Commons (Huang K. et al., NeurIPS Datasets & Benchmarks 2021)
via Harvard Dataverse. Label: 1 = hERG blocker (IC50 < 10 uM), 0 = non-blocker.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

HERG_KARIM = {
    "name": "TDC hERG_Karim",
    "url": "https://dataverse.harvard.edu/api/access/datafile/6822246",
    "filename": "herg_karim.tab",
    "sha256": "b47cbff0d65bbb5c6ade5ecd4c5bab20158c6cbf631a68f355efbe7e5fafc099",
    "endpoint": "binary hERG blockade, IC50 < 10 uM = 1",
    "citation": "Karim A. et al. J Cheminform 13, 60 (2021). doi:10.1186/s13321-021-00541-z",
}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(raw_dir: str | Path, spec: dict = HERG_KARIM) -> Path:
    """Download once, then always verify the checksum so a silently changed file fails loudly."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / spec["filename"]
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(spec["url"], tmp)
        tmp.replace(dest)
    got = sha256(dest)
    if got != spec["sha256"]:
        raise ValueError(f"checksum mismatch for {dest}: expected {spec['sha256']}, got {got}")
    return dest


def load_raw(path: str | Path) -> pd.DataFrame:
    """Return columns source_id, smiles, label (int 0/1) in file order."""
    df = pd.read_csv(path, sep="\t")
    missing = {"Drug_ID", "Drug", "Y"} - set(df.columns)
    if missing:
        raise ValueError(f"unexpected columns, missing {sorted(missing)}")
    out = pd.DataFrame({"source_id": df["Drug_ID"].astype(str), "smiles": df["Drug"].astype(str),
                        "label": df["Y"]})
    if not set(out["label"].dropna().unique()) <= {0, 1}:
        raise ValueError("labels must be 0/1")
    return out
