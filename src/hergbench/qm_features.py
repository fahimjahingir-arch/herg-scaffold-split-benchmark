"""Turning xTB results into model features, with the size confound handled explicitly.

Two decisions are encoded here and both are arguable, which is why they are in one small
module rather than scattered through a pipeline:

* **Extensive quantities are normalized or excluded.** A GFN2 total energy is extensive -
  roughly proportional to the number of electrons - so including it would hand the model a
  molecular-weight proxy dressed as quantum chemistry. It is not exposed as a feature.
  Dipole is intensive-ish but still grows with size, so heavy-atom count is always available
  as an explicit control column rather than being left implicit.
* **Ensembles are summarized, not averaged away.** Where several conformers are computed, the
  mean, standard deviation and range of each quantity are kept: the spread across conformers
  is itself a feature (a rigid molecule has none) and collapsing to a mean discards it.
  Boltzmann weighting is deliberately *not* applied by default, because it is only valid
  within one species at one protonation state and invites silent misuse.
"""
from __future__ import annotations

import math

#: Per-molecule feature columns produced from a single conformer.
SINGLE_FEATURES = ("qm_homo_ev", "qm_lumo_ev", "qm_gap_ev", "qm_dipole_debye",
                   "qm_q_max", "qm_q_min", "qm_q_span")
#: Ensemble summaries added when more than one conformer is computed.
ENSEMBLE_SUFFIXES = ("_mean", "_sd", "_range")
#: Control columns that are not QM at all; they exist so a QM gain can be separated from a
#: size effect, and they must be present in the matched classical baseline too.
CONTROL_FEATURES = ("qm_n_heavy_atoms", "qm_n_conformers_used")

FEATURE_NAMES = (*SINGLE_FEATURES, *CONTROL_FEATURES)


def single_conformer_features(result, *, n_heavy_atoms: int) -> dict[str, float]:
    """Features from one calculation. Returns NaN for anything the parse did not yield."""
    nan = float("nan")
    if result is None or not getattr(result, "ok", False):
        return {**{k: nan for k in SINGLE_FEATURES},
                "qm_n_heavy_atoms": float(n_heavy_atoms), "qm_n_conformers_used": 0.0}
    q_max, q_min = result.q_max, result.q_min
    return {
        "qm_homo_ev": _f(result.homo_ev),
        "qm_lumo_ev": _f(result.lumo_ev),
        "qm_gap_ev": _f(result.gap_ev),
        "qm_dipole_debye": _f(result.dipole_debye),
        "qm_q_max": _f(q_max),
        "qm_q_min": _f(q_min),
        # Charge span: the most polarized pair of atoms, a crude but intensive summary that
        # does not grow with molecular size the way a sum of absolute charges would.
        "qm_q_span": _f(q_max - q_min) if q_max is not None and q_min is not None else nan,
        "qm_n_heavy_atoms": float(n_heavy_atoms),
        "qm_n_conformers_used": 1.0,
    }


def ensemble_features(results, *, n_heavy_atoms: int) -> dict[str, float]:
    """Mean, SD and range of each quantity over the conformers that succeeded.

    Conformers that failed are excluded from the summary but counted: a molecule whose
    ensemble collapsed to one usable conformer is not the same datum as a rigid one, and
    ``qm_n_conformers_used`` is what distinguishes them.
    """
    ok = [r for r in results if getattr(r, "ok", False)]
    out: dict[str, float] = {"qm_n_heavy_atoms": float(n_heavy_atoms),
                             "qm_n_conformers_used": float(len(ok))}
    for name in SINGLE_FEATURES:
        values = [v for v in (single_conformer_features(r, n_heavy_atoms=n_heavy_atoms)[name]
                              for r in ok) if not math.isnan(v)]
        if values:
            mean = sum(values) / len(values)
            var = sum((v - mean) ** 2 for v in values) / len(values) if len(values) > 1 else 0.0
            out[name + "_mean"] = mean
            out[name + "_sd"] = math.sqrt(var)
            out[name + "_range"] = max(values) - min(values)
        else:
            for suffix in ENSEMBLE_SUFFIXES:
                out[name + suffix] = float("nan")
    return out


def ensemble_feature_names() -> tuple[str, ...]:
    return (*(n + s for n in SINGLE_FEATURES for s in ENSEMBLE_SUFFIXES), *CONTROL_FEATURES)


def coverage_table(records) -> dict:
    """Coverage and failure strata, which the pilot's acceptance criterion reads.

    Reported as counts per status rather than one success rate, because *which* molecules
    fail decides whether a complete-case analysis is biased.
    """
    by_status: dict[str, int] = {}
    for r in records:
        by_status[getattr(r, "status", "unknown")] = by_status.get(
            getattr(r, "status", "unknown"), 0) + 1
    n = len(records)
    n_ok = by_status.get("ok", 0)
    return {"n": n, "n_ok": n_ok, "coverage": (n_ok / n) if n else 0.0,
            "by_status": dict(sorted(by_status.items()))}


def _f(value) -> float:
    return float("nan") if value is None else float(value)
