"""Diagnostic utility summaries shared by every lead set and every cohort.

Measurement gap, gap closure, missed cases per 100 positives, and decision-curve
net benefit. No threshold is chosen here.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np


def measurement_gap(auc_extra_lead: float, auc_best_single_lead: float) -> float:
    """AUROC of a measured extra lead minus the best single-lead model."""
    return float(auc_extra_lead) - float(auc_best_single_lead)


def gap_closure(auc_method: float, auc_best_single_lead: float, auc_full: float) -> float:
    """Fraction of the full-lead advantage a method recovers.

    Undefined, and returned as NaN, when the full 12-lead does not beat the best
    single-lead model. Dividing by a non-positive gap would invent a closure rate.
    """
    span = float(auc_full) - float(auc_best_single_lead)
    if not np.isfinite(span) or span <= 0:
        return float("nan")
    return (float(auc_method) - float(auc_best_single_lead)) / span


def misses_per_100(sensitivity: float) -> float:
    """Positives missed per 100 positives, at a threshold fixed elsewhere."""
    s = float(sensitivity)
    if not np.isfinite(s) or s < 0 or s > 1:
        raise ValueError("sensitivity must lie in [0, 1]")
    return 100.0 * (1.0 - s)


def net_benefit(y_true: Sequence[int], scores: Sequence[float], threshold: float) -> Dict[str, float]:
    """Decision-curve net benefit at one probability threshold.

    NB = TP/n − FP/n · pt/(1−pt), with pt the threshold probability. A method
    below the treat-none line (NB = 0) is not useful at that threshold.
    """
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError("labels and scores must align")
    if not 0 < threshold < 1:
        raise ValueError("threshold must lie in (0, 1)")
    pred = s >= threshold
    n = int(y.size)
    if n == 0:
        return {"net_benefit": float("nan"), "tp": 0, "fp": 0, "n": 0}
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    odds = threshold / (1.0 - threshold)
    return {
        "net_benefit": tp / n - (fp / n) * odds,
        "tp": tp,
        "fp": fp,
        "n": n,
    }
