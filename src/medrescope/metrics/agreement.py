"""Regression-to-the-mean and Bland-Altman analysis (addresses W4).

Presacan et al. 2025 reported amplitude attenuation in reconstructed leads as a
regression-to-the-mean effect. Diagnostic supervision could either mitigate or
aggravate it; this module makes that measurable rather than rhetorical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class AgreementResult:
    slope: float
    intercept: float
    r2: float
    bias: float
    sd_diff: float
    loa_low: float
    loa_high: float
    n: int

    def as_dict(self) -> Dict[str, float]:
        return {
            "slope": self.slope,
            "intercept": self.intercept,
            "r2": self.r2,
            "bias": self.bias,
            "sd_diff": self.sd_diff,
            "loa_low": self.loa_low,
            "loa_high": self.loa_high,
            "n": self.n,
        }


def bland_altman(true: np.ndarray, pred: np.ndarray, z: float = 1.96) -> AgreementResult:
    t = np.asarray(true, dtype=float).ravel()
    p = np.asarray(pred, dtype=float).ravel()
    good = np.isfinite(t) & np.isfinite(p)
    t, p = t[good], p[good]
    if t.size < 3:
        nan = float("nan")
        return AgreementResult(nan, nan, nan, nan, nan, nan, nan, int(t.size))
    diff = p - t
    slope, intercept = np.polyfit(t, diff, 1)
    r = np.corrcoef(t, diff)[0, 1]
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    return AgreementResult(
        slope=float(slope),
        intercept=float(intercept),
        r2=float(r ** 2),
        bias=bias,
        sd_diff=sd,
        loa_low=bias - z * sd,
        loa_high=bias + z * sd,
        n=int(t.size),
    )
