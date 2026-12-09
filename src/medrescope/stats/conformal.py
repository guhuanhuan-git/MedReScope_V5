"""Conformal risk control for certificates and for the add-a-lead rule.

One implementation. Calibration uses Fold 8 only; this module does not know
which fold a row came from, and it will not read a label the caller does not
pass in.

The procedure is conformal risk control (Angelopoulos, Bates, Fisch, Lei,
Schuster). For losses L_i(λ) in [0, 1] that are non-increasing in λ,

    bound(λ) = n/(n+1) * mean_i L_i(λ) + 1/(n+1)

and λ̂ is the smallest grid point with bound(λ) ≤ α. If no point qualifies, the
certificate is not issued: a threshold that still exceeds α is not "close
enough".

What this bounds is the expected patient-level loss, not the conditional rate
among the certificates that were issued. The loss is the fraction of a patient's
assessable statements that are false certificates, so abstention costs nothing
and a false certificate costs its share of that patient's statements. The
conditional false-certificate rate is reported beside it and is not the
controlled quantity. The analysis plan states this in those words.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def crc_select(losses: np.ndarray, alpha: float) -> Dict[str, object]:
    """Select the most liberal grid point whose risk bound is at most ``alpha``.

    ``losses`` has shape (n, n_grid). Column 0 is the most liberal setting and
    the last column is the most conservative. Loss must not increase along the
    grid; a reversed grid is an error, not a silent flip.
    """
    losses = np.asarray(losses, dtype=float)
    if losses.ndim != 2 or losses.shape[0] < 1 or losses.shape[1] < 1:
        raise ValueError("losses must have shape (n_calibration, n_grid)")
    if not np.isfinite(losses).all() or np.any((losses < 0) | (losses > 1)):
        raise ValueError("losses must be finite and inside [0, 1]")
    if alpha <= 0 or alpha >= 1:
        raise ValueError("alpha must lie in (0, 1)")
    step = np.diff(losses, axis=1)
    if np.any(step > 1e-8):
        raise ValueError(
            "losses increase along the grid; order it from liberal to conservative"
        )
    n = losses.shape[0]
    risk = losses.mean(axis=0)
    bound = (n / (n + 1.0)) * risk + (1.0 / (n + 1.0))
    ok = np.flatnonzero(bound <= alpha)
    controlled = bool(ok.size)
    index = int(ok[0]) if controlled else None
    return {
        "index": index,
        "controlled": controlled,
        "risk": risk,
        "bound": bound,
        "n": int(n),
    }


def _as_matrix(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 1:
        return a[:, None]
    if a.ndim != 2:
        raise ValueError("expected a vector or a (patients, statements) matrix")
    return a


def _patient_fraction(event: np.ndarray, assessable: np.ndarray):
    """Mean of an event over a patient's assessable statements, and who counts.

    Patients with nothing assessable are excluded from the calibration average.
    Counting them as a loss of zero would make the bound look safer than it is.
    """
    event = _as_matrix(event).astype(bool)
    assessable = _as_matrix(assessable).astype(bool)
    if event.shape != assessable.shape:
        raise ValueError("event and assessable must share a shape")
    num = (event & assessable).sum(axis=1).astype(float)
    den = assessable.sum(axis=1).astype(float)
    out = np.zeros(event.shape[0], dtype=float)
    valid = den > 0
    np.divide(num, den, out=out, where=valid)
    return out, valid


def _grid(values: Sequence[float], name: str) -> np.ndarray:
    grid = np.asarray(list(values), dtype=float)
    if grid.ndim != 1 or grid.size < 2 or np.any(np.diff(grid) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    if grid[0] <= 0 or grid[-1] >= 1:
        raise ValueError(f"{name} points must lie inside (0, 1)")
    return grid


def calibrate_certificate(p_hat: np.ndarray, truth: np.ndarray, assessable: np.ndarray,
                          alpha: float, alpha_prime: float,
                          t_hi_grid: Sequence[float], t_lo_grid: Sequence[float]) -> Dict[str, object]:
    """Choose (t_hi, t_lo) on one calibration set.

    ``p_hat`` is the fraction of posterior draws that carry the statement.
    ``truth`` is the statement on the measured 12-lead. Both are (patients,)
    or (patients, statements).

    The present-side grid sits at or above 0.5 and the absent-side grid sits
    below 0.5, so the two certificates cannot overlap. Each side is the
    conformal-risk-control infimum on its own grid. A side that cannot be
    controlled abstains: :func:`apply_certificate` then issues nothing there.
    """
    p = _as_matrix(np.asarray(p_hat, dtype=float))
    y = _as_matrix(np.asarray(truth, dtype=bool))
    ok = _as_matrix(np.asarray(assessable, dtype=bool))
    if p.shape != y.shape or p.shape != ok.shape:
        raise ValueError("p_hat, truth and assessable must share a shape")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("p_hat must be finite and inside [0, 1]")
    hi_grid = _grid(t_hi_grid, "t_hi_grid")
    lo_grid = _grid(t_lo_grid, "t_lo_grid")
    if lo_grid[-1] >= hi_grid[0]:
        raise ValueError("t_lo grid must sit strictly below the t_hi grid")

    def _column(event) -> np.ndarray:
        frac, valid = _patient_fraction(event, ok)
        if not np.any(valid):
            raise ValueError("calibration set has no assessable statement")
        return frac[valid]

    present = np.column_stack([_column((p >= t) & ~y) for t in hi_grid])
    # High t_lo is liberal for "certified absent". Walk from high to low.
    absent = np.column_stack([_column((p <= t) & y) for t in lo_grid[::-1]])
    hi = crc_select(present, alpha)
    lo = crc_select(absent, alpha_prime)
    t_hi = float(hi_grid[hi["index"]]) if hi["controlled"] else None
    t_lo = float(lo_grid[::-1][lo["index"]]) if lo["controlled"] else None
    return {
        "t_hi": t_hi,
        "t_lo": t_lo,
        "present_controlled": t_hi is not None,
        "absent_controlled": t_lo is not None,
        "present_bound": None if t_hi is None else float(hi["bound"][hi["index"]]),
        "absent_bound": None if t_lo is None else float(lo["bound"][lo["index"]]),
        "n": int(hi["n"]),
    }


def apply_certificate(p_hat: np.ndarray, t_hi: float | None, t_lo: float | None) -> np.ndarray:
    """1 = certified present, -1 = certified absent, 0 = no certificate."""
    p = np.asarray(p_hat, dtype=float)
    out = np.zeros(p.shape, dtype=int)
    if t_hi is not None:
        out[p >= t_hi] = 1
    if t_lo is not None:
        absent = p <= t_lo
        if t_hi is not None:
            absent = absent & (p < t_hi)
        out[absent] = -1
    return out


def certificate_report(calls: np.ndarray, truth: np.ndarray, assessable: np.ndarray) -> Dict[str, float]:
    """Operating characteristics. Conditional rates are descriptive.

    ``unconditional_*`` is the patient-averaged loss that conformal risk control
    bounds. ``conditional_*`` divides by the number of certificates issued.
    """
    calls = _as_matrix(calls)
    truth = _as_matrix(np.asarray(truth, dtype=bool))
    ok = _as_matrix(np.asarray(assessable, dtype=bool))
    false_present = (calls == 1) & ~truth & ok
    false_absent = (calls == -1) & truth & ok
    issued_present = (calls == 1) & ok
    issued_absent = (calls == -1) & ok
    n_ok = int(ok.sum())
    n_present = int(issued_present.sum())
    n_absent = int(issued_absent.sum())

    def _rate(num, den):
        return float(num / den) if den else float("nan")

    def _patient_mean(event) -> float:
        frac, valid = _patient_fraction(event, ok)
        if not np.any(valid):
            return float("nan")
        return float(frac[valid].mean())

    return {
        "n_assessable": n_ok,
        "n_certified_present": n_present,
        "n_certified_absent": n_absent,
        "coverage": _rate(n_present + n_absent, n_ok),
        "conditional_false_present": _rate(int(false_present.sum()), n_present),
        "conditional_false_absent": _rate(int(false_absent.sum()), n_absent),
        "unconditional_false_present": _patient_mean(false_present),
        "unconditional_false_absent": _patient_mean(false_absent),
    }


# --------------------------------------------------------------------------
# Add-a-lead rule. Loss is unconditional and matches the written guarantee:
# the 12-lead says refer, and the rule neither alarms nor asks for another lead.
# --------------------------------------------------------------------------
def uncertainty_score(abstain_fraction: np.ndarray, referral_probability: np.ndarray) -> np.ndarray:
    """Pre-specified score. High means "do not stop".

    The two ingredients are the fraction of referral statements with no
    certificate, and how close the referral probability sits to one half.
    The score is the larger of the two, so either kind of doubt escalates.
    """
    abstain = np.asarray(abstain_fraction, dtype=float)
    p = np.asarray(referral_probability, dtype=float)
    if abstain.shape != p.shape:
        raise ValueError("abstain fraction and referral probability must share a shape")
    if np.any((abstain < 0) | (abstain > 1)) or np.any((p < 0) | (p > 1)):
        raise ValueError("scores must lie in [0, 1]")
    gray = 1.0 - 2.0 * np.abs(p - 0.5)
    return np.maximum(abstain, gray)


def prepare_triage_inputs(
    abstain_fraction: np.ndarray,
    referral_probability: np.ndarray,
    alarm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Enforce clinical stop-on-alarm so missed-referral loss stays monotone in ``tau``.

    Once an alarm fires at stage ``j``, the patient is referred immediately
    (``score=0.0`` so even the most conservative ``tau`` stops there, and
    ``alarm_cum`` stays True for any subsequent stage index).
    """
    base_scores = uncertainty_score(abstain_fraction, referral_probability)
    alm = np.asarray(alarm, dtype=bool)
    if alm.shape != base_scores.shape or alm.ndim != 2:
        raise ValueError("alarm must be 2D and match score shape")
    alarm_cum = np.maximum.accumulate(alm, axis=1)
    scores = np.where(alarm_cum, 0.0, base_scores)
    return scores, alarm_cum


def stop_stage(scores: np.ndarray, tau: float) -> np.ndarray:
    """First stage whose score is ≤ τ. The last stage always stops."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2:
        raise ValueError("scores must have shape (patients, stages)")
    n, k = scores.shape
    stage = np.full(n, k - 1, dtype=int)
    pending = np.ones(n, dtype=bool)
    for j in range(k - 1):
        take = pending & (scores[:, j] <= tau)
        stage[take] = j
        pending[take] = False
    return stage


def missed_referral(stage: np.ndarray, alarm: np.ndarray, needs_referral: np.ndarray) -> np.ndarray:
    """1 when the patient needs referral, we stopped, and that stage did not alarm."""
    stage = np.asarray(stage, dtype=int)
    alarm = np.asarray(alarm, dtype=bool)
    y = np.asarray(needs_referral, dtype=bool)
    if alarm.shape[0] != stage.shape[0] or alarm.shape[0] != y.shape[0]:
        raise ValueError("stage, alarm and labels must align")
    decided = alarm[np.arange(alarm.shape[0]), stage]
    return (y & ~decided).astype(float)


def triage_curve(scores: np.ndarray, alarm: np.ndarray, needs_referral: np.ndarray,
                 tau_grid: Sequence[float]) -> Dict[str, np.ndarray]:
    """Add-a-lead rate and missed-referral rate at every τ, liberal first."""
    taus = np.asarray(list(tau_grid), dtype=float)
    if np.any(np.diff(taus) > 0):
        raise ValueError("tau grid must run from liberal (high τ, stop early) to conservative")
    add_rate = np.empty(taus.size)
    miss = np.empty(taus.size)
    for i, tau in enumerate(taus):
        stage = stop_stage(scores, float(tau))
        add_rate[i] = float(np.mean(stage > 0))
        miss[i] = float(np.mean(missed_referral(stage, alarm, needs_referral)))
    return {"tau": taus, "add_rate": add_rate, "miss_rate": miss}


def calibrate_tau(scores: np.ndarray, alarm: np.ndarray, needs_referral: np.ndarray,
                  beta: float, tau_grid: Sequence[float]) -> Dict[str, object]:
    """Smallest escalation that keeps the missed-referral bound ≤ β.

    ``tau_grid`` is ordered from high (stop at the first stage) to low (escalate).
    The loss falls along that order. If even full escalation does not control β,
    ``tau`` is None: the rule cannot make the guarantee and must not pretend to.
    """
    taus = np.asarray(list(tau_grid), dtype=float)
    losses = np.column_stack([
        missed_referral(stop_stage(scores, float(tau)), alarm, needs_referral)
        for tau in taus
    ])
    selected = crc_select(losses, beta)
    tau = None if selected["index"] is None else float(taus[selected["index"]])
    return {
        "tau": tau,
        "controlled": selected["controlled"],
        "bound": None if selected["index"] is None else float(selected["bound"][selected["index"]]),
        "n": selected["n"],
        "curve": triage_curve(scores, alarm, needs_referral, taus),
    }
