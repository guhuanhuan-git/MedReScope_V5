"""Synthetic ECG generator with analytically known ST/T/QRS morphology.

Used to validate the measurement module itself before it is pointed at data
(analysis plan §6.4, item 1).
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def beat_template(tau: np.ndarray, *, st_mv: float, t_mv: float, qrs_mv: float,
                  qrs_sigma_ms: float, t_peak_ms: float) -> np.ndarray:
    sr = qrs_sigma_ms / 1000.0
    qrs = qrs_mv * np.exp(-0.5 * (tau / sr) ** 2) - 0.45 * qrs_mv * np.exp(
        -0.5 * ((tau - 0.035) / (1.15 * sr)) ** 2
    )
    st = st_mv * (_sigmoid((tau - 0.050) / 0.003) - _sigmoid((tau - 0.190) / 0.006))
    tw = t_mv * np.exp(-0.5 * ((tau - t_peak_ms / 1000.0) / 0.050) ** 2)
    return qrs + st + tw


def synth_leads(fs: float = 100.0, duration_s: float = 10.0, hr: float = 60.0,
                st_mv: float = 0.0, t_mv: float = 0.3, qrs_mv: float = 1.0,
                qrs_sigma_ms: float = 12.0, t_peak_ms: float = 250.0,
                lead_scale: dict[str, float] | None = None,
                noise_mv: float = 0.004, seed: int = 0):
    """Return (x, truth) with x shaped (leads, samples) for the 8 independent leads."""
    lead_scale = lead_scale or {}
    names = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    n = int(round(duration_s * fs))
    t = np.arange(n) / fs
    rr = 60.0 / hr
    beat_times = np.arange(0.6, duration_s - 0.2, rr)
    rng = np.random.default_rng(seed)

    x = np.zeros((len(names), n), dtype=float)
    for k, name in enumerate(names):
        scale = lead_scale.get(name, 1.0)
        sig = np.zeros(n, dtype=float)
        for tb in beat_times:
            tau = t - tb
            sig += beat_template(
                tau,
                st_mv=st_mv * scale,
                t_mv=t_mv * scale,
                qrs_mv=qrs_mv * scale,
                qrs_sigma_ms=qrs_sigma_ms,
                t_peak_ms=t_peak_ms,
            )
        sig += rng.normal(0.0, noise_mv, size=n)
        x[k] = sig

    truth = {
        "lead_names": names,
        "fs": fs,
        "st_mv": st_mv,
        "t_mv": t_mv,
        "qrs_p2p_mv": 1.45 * qrs_mv,
        "qrs_sigma_ms": qrs_sigma_ms,
        "r_times_s": beat_times,
        "lead_scale": lead_scale,
    }
    return x, truth
