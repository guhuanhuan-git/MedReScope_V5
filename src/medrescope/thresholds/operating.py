"""Operating-threshold rules -- one implementation for every detector.

The nominal specificity is a *target*; the achieved specificity is always
recomputed on the evaluation cohort and reported (fixes the hardcoded 0.9000).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def quantile_threshold(negative_scores, target_specificity: float = 0.90) -> float:
    """Score threshold that puts ``target_specificity`` of negatives below it."""
    s = np.asarray(negative_scores, dtype=float).ravel()
    s = s[np.isfinite(s)]
    if s.size == 0:
        raise ValueError("no finite negative scores to set a threshold on")
    if not 0.0 < target_specificity < 1.0:
        raise ValueError("target_specificity must be in (0, 1)")
    return float(np.quantile(s, target_specificity))


def apply_threshold(scores, y_true, threshold: float) -> Dict[str, float]:
    """Sensitivity/specificity at a frozen threshold, measured -- not assumed."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(y_true).astype(bool)
    good = np.isfinite(s)
    s, y = s[good], y[good]
    pred = s >= threshold
    tp = int(np.sum(pred & y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    fp = int(np.sum(pred & ~y))
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "threshold": float(threshold),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "n_pos": tp + fn, "n_neg": tn + fp,
    }
