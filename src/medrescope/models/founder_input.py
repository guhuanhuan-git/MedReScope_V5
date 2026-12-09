"""ECGFounder input tensor, matching the published preprocessing.

Verified against PKUDigitalHealth/ECGFounder ``util.filter_bandpass`` and
``dataset.py`` (2026-12-07):

* 12 leads in the order I, II, III, aVR, aVL, aVF, V1–V6
* 10 s at 500 Hz, 5000 samples
* 50 Hz notch (Q = 30), then a 4th-order Butterworth bandpass at 0.67–40 Hz,
  then a 0.4 s median-filter baseline subtraction
* z-score with the population standard deviation

Their loader replaces NaN with 0. This one does not: a non-finite sample is an
error. Leads that were never observed are a different thing. They are left at 0
after the z-score is computed on the observed samples only, and the mask is
returned. Putting zeros in before the z-score would change the scale of the
leads that were actually recorded.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, medfilt

from ..preprocess.signal import resample_to

LEAD_ORDER = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
N_SAMPLES = 5000
FS = 500.0


def founder_filter(x: np.ndarray, fs: float, notch_hz: float, notch_q: float,
                   band_low: float, band_high: float, band_order: int,
                   baseline_s: float) -> np.ndarray:
    """``x`` is (leads, time). Same three steps as ECGFounder's ``filter_bandpass``."""
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("ECGFounder input has NaN or Inf; it is not replaced with 0")
    b, a = iirnotch(notch_hz, notch_q, fs=fs)
    y = filtfilt(b, a, x, axis=-1)
    b, a = butter(N=band_order, Wn=[band_low, band_high], btype="bandpass", fs=fs)
    y = filtfilt(b, a, y, axis=-1)
    kernel = int(baseline_s * fs) + 1
    if kernel % 2 == 0:
        kernel += 1
    baseline = np.stack([medfilt(y[i], kernel_size=kernel) for i in range(y.shape[0])])
    return y - baseline


def _to_length(x: np.ndarray, n: int) -> np.ndarray:
    t = x.shape[-1]
    if t == n:
        return x
    if t > n:
        return x[..., :n]
    pad = n - t
    return np.pad(x, [(0, 0), (0, pad)])


def prepare_founder(x: np.ndarray, fs: float, lead_names: Sequence[str], cfg,
                    observed: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(12, 5000)`` and a boolean mask of the leads that carry signal.

    ``x`` is (leads, time) in mV. Limb leads that are not in ``x`` are derived
    from I and II. A lead not in ``observed`` is masked.
    """
    from ..morphology.features import expand_standard_12

    names = list(lead_names)
    observed_set = set(names if observed is None else observed)
    if {"I", "II"}.issubset(observed_set):
        observed_set.update(["III", "aVR", "aVL", "aVF"])
    target_n = int(cfg.get("founder.samples"))
    target_fs = float(cfg.get("founder.fs_hz"))
    twelve, full_names = expand_standard_12(np.asarray(x, dtype=float)[None, ...], names)
    twelve = twelve[0]
    if abs(fs - target_fs) > 1e-6:
        twelve = resample_to(twelve, fs, target_fs)
    twelve = _to_length(twelve, target_n)
    keep = np.array([name in observed_set for name in full_names], dtype=bool)
    if not keep.any():
        raise ValueError("no observed lead to normalise")
    filtered = twelve.copy()
    filtered[keep] = founder_filter(
        twelve[keep], target_fs,
        notch_hz=float(cfg.get("founder.notch_hz")),
        notch_q=float(cfg.get("founder.notch_q")),
        band_low=float(cfg.get("founder.band_low_hz")),
        band_high=float(cfg.get("founder.band_high_hz")),
        band_order=int(cfg.get("founder.band_order")),
        baseline_s=float(cfg.get("founder.baseline_kernel_s")),
    )
    observed_values = filtered[keep]
    scale = float(observed_values.std()) + 1e-8
    centred = (filtered - float(observed_values.mean())) / scale
    centred[~keep] = 0.0
    return centred.astype(np.float32), keep
