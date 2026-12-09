"""Tables that every later figure is allowed to read.

Each function returns a dataframe. The script writes it under
``results/summary/``. No number that belongs in the paper is computed anywhere
else.
"""

from __future__ import annotations

from typing import Sequence

from pathlib import Path

import numpy as np
import pandas as pd

from ..models.leads import REFERRAL_CLASSES, needs_referral
from ..stats.auc import auprc, roc_auc
from ..stats.utility import gap_closure, measurement_gap, misses_per_100
from ..thresholds.operating import apply_threshold, quantile_threshold


def diagnosis_row(cohort: str, method: str, task: str, y_true, scores,
                  threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    operating = apply_threshold(s, y, threshold)
    return {
        "cohort": cohort,
        "method": method,
        "task": task,
        "auroc": roc_auc(y, s),
        "auprc": auprc(y, s),
        "sensitivity": operating["sensitivity"],
        "specificity": operating["specificity"],
        "threshold": operating["threshold"],
        "n": int(np.isfinite(s).sum()),
        "n_positive": int(np.sum(y[np.isfinite(s)] == 1)),
        "misses_per_100": misses_per_100(operating["sensitivity"])
        if np.isfinite(operating["sensitivity"]) else float("nan"),
    }


def threshold_on_fold8(y_fold8, scores_fold8, target_specificity: float) -> float:
    y = np.asarray(y_fold8).astype(bool)
    s = np.asarray(scores_fold8, dtype=float)
    negative = s[(~y) & np.isfinite(s)]
    return quantile_threshold(negative, target_specificity)


def gap_from_aucs(cohort: str, task: str, method: str, auc_method: float,
                  auc_best_single: float, auc_full: float, auc_extra_lead: float) -> dict:
    """One row of the measurement-gap table.

    ``auc_extra_lead`` is the measured I+II model. ``auc_method`` is the row's
    own method, which may be that extra lead, a generator, or the full 12-lead.
    """
    return {
        "cohort": cohort,
        "task": task,
        "method": method,
        "auc_method": float(auc_method),
        "auc_extra_lead": float(auc_extra_lead),
        "auc_best_single": float(auc_best_single),
        "auc_full": float(auc_full),
        "measurement_gap": measurement_gap(auc_extra_lead, auc_best_single),
        "gap_closure": gap_closure(auc_method, auc_best_single, auc_full),
    }


def referral_task(y: np.ndarray, class_names: Sequence[str]) -> np.ndarray:
    return needs_referral(y, class_names).astype(int)


def class_index(class_names: Sequence[str], task: str) -> int | None:
    if task == "referral":
        return None
    if task not in REFERRAL_CLASSES and task not in class_names:
        raise KeyError(task)
    return list(class_names).index(task)


def write_table(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
