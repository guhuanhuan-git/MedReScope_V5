"""Canonical physiology metrics: ST/T/QRS error, PhysOK, four-state decomposition.

There is exactly one implementation of each definition. Every call site must use
these functions; argparse-level tolerances come from ``configs/base.yaml``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

from ..morphology.features import MorphologyResult


# --------------------------------------------------------------------------
# element-wise error metrics
# --------------------------------------------------------------------------
def leadwise_abs_error(real: np.ndarray, gen: np.ndarray) -> np.ndarray:
    """(n, L) -> (n, L) absolute error, NaN where either side is invalid."""
    return np.abs(np.asarray(gen, dtype=float) - np.asarray(real, dtype=float))


def st_mae(real: MorphologyResult, gen: MorphologyResult, leads: Sequence[str] | None = None,
           which: str = "st60") -> np.ndarray:
    """Per-record mean absolute ST error across the requested leads (mV)."""
    a = getattr(real, which)
    b = getattr(gen, which)
    return _nanmean_across_leads(leadwise_abs_error(a, b), real.lead_names, leads)


def _nanmean_across_leads(err: np.ndarray, names: Sequence[str], leads: Sequence[str] | None) -> np.ndarray:
    if leads is not None:
        idx = [names.index(l) for l in leads if l in names]
        if not idx:
            raise KeyError(f"none of {leads} present in {list(names)}")
        err = err[:, idx]
    with np.errstate(invalid="ignore"):
        n_valid = np.sum(np.isfinite(err), axis=1)
        total = np.nansum(err, axis=1)
    out = np.full(err.shape[0], np.nan)
    good = n_valid > 0
    out[good] = total[good] / n_valid[good]
    return out


def t_concordance(real: MorphologyResult, gen: MorphologyResult,
                  leads: Sequence[str] | None = None) -> np.ndarray:
    """Fraction of comparable leads with matching T polarity.

    Leads where either waveform has a flat T wave (|T| < deadband) are not
    comparable and are excluded from the denominator (fixes noise-driven sign
    flips). Records with no comparable lead return NaN.
    """
    names = real.lead_names
    idx = list(range(len(names))) if leads is None else [names.index(l) for l in leads if l in names]
    pr = real.t_polarity[:, idx]
    pg = gen.t_polarity[:, idx]
    comparable = (pr != 0) & (pg != 0)
    match = (pr == pg) & comparable
    n = comparable.sum(axis=1)
    out = np.full(pr.shape[0], np.nan)
    good = n > 0
    out[good] = match.sum(axis=1)[good] / n[good]
    return out


def qrs_ratio(real: MorphologyResult, gen: MorphologyResult,
              leads: Sequence[str] | None = None, min_real_mv: float = 0.05) -> np.ndarray:
    """Per-record median of gen/real QRS peak-to-peak amplitude.

    Median (not mean) so one failed lead with a near-zero denominator cannot
    dominate (fixes M2). Leads with real QRS < ``min_real_mv`` are skipped.
    """
    names = real.lead_names
    if leads is None:
        leads = list(names)
    idx = [names.index(l) for l in leads if l in names]
    a = real.qrs_amp[:, idx]
    b = gen.qrs_amp[:, idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = b / a
    r[~np.isfinite(r) | (a < min_real_mv)] = np.nan
    n_valid = np.sum(np.isfinite(r), axis=1)
    out = np.full(r.shape[0], np.nan)
    for i in range(r.shape[0]):
        if n_valid[i] > 0:
            out[i] = float(np.nanmedian(r[i]))
    return out


# --------------------------------------------------------------------------
# composite preservation criterion
# --------------------------------------------------------------------------
@dataclass
class PhysOKResult:
    ok: np.ndarray            # (n,) bool
    valid: np.ndarray         # (n,) bool, False when a component could not be measured
    st_err: np.ndarray
    t_conc: np.ndarray
    qrs_ratio: np.ndarray
    band: str


def physok(real: MorphologyResult, gen: MorphologyResult, cfg, band: str = "primary") -> PhysOKResult:
    if band == "primary":
        st_tol = cfg.get("physok.st_tolerance_mv")
        t_min = cfg.get("physok.t_concordance_min")
        q_lo = cfg.get("physok.qrs_ratio_min")
        q_hi = cfg.get("physok.qrs_ratio_max")
    else:
        st_tol = cfg.get(f"physok.sensitivity_bands.{band}.st_tolerance_mv")
        t_min = cfg.get(f"physok.sensitivity_bands.{band}.t_concordance_min")
        q_lo = cfg.get(f"physok.sensitivity_bands.{band}.qrs_ratio_min")
        q_hi = cfg.get(f"physok.sensitivity_bands.{band}.qrs_ratio_max")
    if None in (st_tol, t_min, q_lo, q_hi):
        raise ValueError(
            f"PhysOK band '{band}' is not set. Freeze it from the MDD analysis "
            "before running any evaluation (analysis_plan §7)."
        )

    st = st_mae(real, gen)
    tc = t_concordance(real, gen, leads=cfg.get("leads.precordial"))
    qr = qrs_ratio(real, gen, leads=cfg.get("leads.precordial"))
    valid = np.isfinite(st) & np.isfinite(qr)  # t-concordance may be NaN if all T flat
    with np.errstate(invalid="ignore"):
        ok = (st <= st_tol) & (qr >= q_lo) & (qr <= q_hi)
        tc_ok = np.where(np.isfinite(tc), tc >= t_min, True)  # no comparable T -> not failed on T
        ok = ok & tc_ok
    ok = ok & valid
    return PhysOKResult(ok=ok, valid=valid, st_err=st, t_conc=tc, qrs_ratio=qr, band=band)


# --------------------------------------------------------------------------
# four-state decomposition
# --------------------------------------------------------------------------
STATE_NAMES = ("A", "B", "C", "D")


def four_state(diag_ok: np.ndarray, phys_ok: np.ndarray) -> np.ndarray:
    """Map to A/B/C/D.

    A = diagnostic correct AND physiology preserved
    B = diagnostic correct AND physiology failed   (the dissociation state)
    C = diagnostic incorrect AND physiology preserved
    D = diagnostic incorrect AND physiology failed
    """
    d = np.asarray(diag_ok, dtype=bool)
    p = np.asarray(phys_ok, dtype=bool)
    out = np.empty(d.size, dtype="<U1")
    out[d & p] = "A"
    out[d & ~p] = "B"
    out[~d & p] = "C"
    out[~d & ~p] = "D"
    return out


def four_state_table(diag_ok: np.ndarray, phys_ok: np.ndarray,
                     y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    """Counts with explicit numerators and denominators for every denominator.

    Reporting only percentages is not acceptable: each rate carries ``num`` and
    ``den`` so that a reader can recompute it.
    """
    d = np.asarray(diag_ok, dtype=bool)
    p = np.asarray(phys_ok, dtype=bool)
    y = np.asarray(y_true, dtype=bool)
    yh = np.asarray(y_pred, dtype=bool)
    tp = y & yh
    state = four_state(d, p)

    def rate(mask_num: np.ndarray, mask_den: np.ndarray) -> Dict[str, float]:
        den = int(mask_den.sum())
        num = int((mask_num & mask_den).sum())
        return {"num": num, "den": den, "pct": (100.0 * num / den) if den else float("nan")}

    out: Dict[str, object] = {
        "n": int(d.size),
        "n_diag_ok": int(d.sum()),
        "n_true_pos": int(y.sum()),
        "n_tp_detected": int(tp.sum()),
        "counts": {s: int((state == s).sum()) for s in STATE_NAMES},
    }
    b = state == "B"
    out["state_b"] = {
        "all": rate(b, np.ones_like(b)),
        "among_diag_ok": rate(b, d),
        "among_true_pos": rate(b, y),
        "among_tp_detected": rate(b, tp),
    }
    out["state_a"] = {
        "all": rate(state == "A", np.ones_like(b)),
        "among_diag_ok": rate(state == "A", d),
    }
    return out
