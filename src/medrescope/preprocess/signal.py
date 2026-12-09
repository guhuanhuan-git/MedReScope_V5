"""Identical preprocessing for both cohorts (fixes M3).

Both datasets are 500 Hz natively. Both are decimated with
``scipy.signal.resample_poly`` (Kaiser-windowed anti-aliasing FIR), never with a
boxcar mean, so the two cohorts pass through exactly the same filter chain.
"""

from __future__ import annotations

from math import gcd
from typing import Dict, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly


def to_millivolt(sig: np.ndarray, units: str) -> Tuple[np.ndarray, str]:
    """Convert a WFDB physical signal to mV, verifying the declared unit."""
    u = (units or "").strip().lower()
    x = np.asarray(sig, dtype=float)
    if u in ("mv", "millivolt", "millivolts"):
        return x, "mV"
    if u in ("uv", "µv", "μv", "microvolt", "microvolts"):
        return x / 1000.0, "uV->mV"
    raise ValueError(f"unsupported signal unit '{units}'; refusing to guess a scale")


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 2) -> np.ndarray:
    nyq = fs / 2.0
    if not (0 < low < high < nyq):
        raise ValueError(f"invalid band {low}-{high} Hz for fs={fs}")
    b, a = butter(order, [low / nyq, high / nyq], btype="band")
    return filtfilt(b, a, x, axis=-1)


def highpass(x: np.ndarray, fs: float, cutoff: float, order: int = 2) -> np.ndarray:
    b, a = butter(order, cutoff / (fs / 2.0), btype="high")
    return filtfilt(b, a, x, axis=-1)


def notch(x: np.ndarray, fs: float, freq: float, q: float = 30.0) -> np.ndarray:
    if freq >= fs / 2.0:
        return x
    b, a = iirnotch(freq / (fs / 2.0), q)
    return filtfilt(b, a, x, axis=-1)


def resample_to(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-9:
        return x
    g = gcd(int(round(fs_in)), int(round(fs_out)))
    up, down = int(round(fs_out)) // g, int(round(fs_in)) // g
    return resample_poly(x, up=up, down=down, axis=-1, window=("kaiser", 5.0))


def preprocess_record(x_raw: np.ndarray, fs_in: float, cfg) -> np.ndarray:
    """Baseline -> mains notch -> single anti-aliased decimation."""
    x = np.asarray(x_raw, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("NaN/Inf in raw signal: fix the reader, never impute with 0")
    if cfg.get("preprocess.highpass.zero_phase"):
        x = highpass(x, fs_in, cfg.get("preprocess.highpass.cutoff_hz"),
                     cfg.get("preprocess.highpass.order"))
    if cfg.get("preprocess.notch.enable"):
        x = notch(x, fs_in, cfg.get("preprocess.notch.freq_hz"), cfg.get("preprocess.notch.q"))
    return resample_to(x, fs_in, cfg.get("sampling.analysis_hz"))


# --------------------------------------------------------------------------
# quality control
# --------------------------------------------------------------------------
def is_pacemaker(value: object) -> bool:
    """Safely interpret PTB-XL / metadata pacemaker indicators (never bool(nan))."""
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.number)):
        if np.isnan(value):
            return False
        return bool(value)
    if isinstance(value, str):
        s = value.strip().lower()
        return s not in {"", "nan", "none", "null", "false", "0", "no", "nein"}
    return bool(value)


def _max_constant_run(lead: np.ndarray) -> int:
    d = np.diff(lead)
    best = cur = 0
    for v in d:
        if v == 0:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best + (1 if best else 0)


def _max_extreme_run(lead: np.ndarray, tol: float = 1e-9) -> int:
    """Longest consecutive run of samples pinned at the lead's finite min or max."""
    lead = np.asarray(lead, dtype=float)
    finite = lead[np.isfinite(lead)]
    if finite.size == 0:
        return 0
    mn = float(np.min(finite))
    mx = float(np.max(finite))
    if mx - mn <= tol:
        return int(finite.size)
    best = 0
    for edge in (mn, mx):
        cur = 0
        for v in lead:
            if np.isfinite(v) and abs(float(v) - edge) <= tol:
                cur += 1
                if cur > best:
                    best = cur
            else:
                cur = 0
    return best


def qc_record(x: np.ndarray, fs: float, cfg, meta: Dict | None = None) -> Dict[str, object]:
    """Return per-record QC flags. ``x`` is (L, T) in mV."""
    x = np.asarray(x, dtype=float)
    meta = meta or {}
    flags: Dict[str, object] = {
        "n_nan": int(np.sum(~np.isfinite(x))),
        "flat_leads": [],
        "max_abs_mv": float(np.nanmax(np.abs(x))) if np.isfinite(x).any() else float("nan"),
        "clipped_leads": [],
        "n_beats": 0,
        "reasons": [],
    }
    if flags["n_nan"]:
        flags["reasons"].append("nan")

    std = np.nanstd(x, axis=1)
    ptp = np.nanmax(x, axis=1) - np.nanmin(x, axis=1)
    flat = (std < cfg.get("qc.flat_std_mv")) | (ptp < cfg.get("qc.flat_ptp_mv"))
    flags["flat_leads"] = [int(i) for i in np.where(flat)[0]]
    if flags["flat_leads"]:
        flags["reasons"].append("flat_lead")

    min_run = cfg.get("qc.clip_min_run")
    clipped = [i for i in range(x.shape[0]) if _max_extreme_run(x[i]) >= min_run]
    flags["clipped_leads"] = clipped
    if clipped:
        flags["reasons"].append("clip")

    if np.isfinite(flags["max_abs_mv"]) and flags["max_abs_mv"] > cfg.get("qc.max_abs_mv"):
        flags["reasons"].append("extreme_amplitude")

    pacemaker = is_pacemaker(meta.get("pacemaker", False))
    if pacemaker and cfg.get("qc.exclude_pacemaker"):
        flags["reasons"].append("pacemaker")

    flags["passed"] = len(flags["reasons"]) == 0
    return flags
