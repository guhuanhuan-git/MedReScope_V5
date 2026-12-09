"""Linear transfer from a clinical lead to a watch lead.

Fitted from the paired simulator recordings (clinical system versus each watch
on the same waveform). Nothing in this module is a measured Apple, Samsung,
Fitbit or Withings response: those numbers are produced by ``fit_response``
when the recordings are available, and until then ``apply_response`` only runs
on a response object the caller supplies.

The filter keeps the clinical phase and replaces the amplitude spectrum, which
is the zero-phase version of "the watch scaled each frequency by this much".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WatchResponse:
    name: str
    gain: float
    freqs_hz: np.ndarray
    magnitude: np.ndarray
    st_error_mv: float | None = None


def fit_response(name: str, freqs_hz, clinical_amplitude, watch_amplitude,
                 st_clinical_mv: float | None = None,
                 st_watch_mv: float | None = None) -> WatchResponse:
    """Magnitude ratio watch/clinical, and the ST error in mV if both are given."""
    freqs = np.asarray(freqs_hz, dtype=float)
    clinical = np.asarray(clinical_amplitude, dtype=float)
    watch = np.asarray(watch_amplitude, dtype=float)
    if freqs.shape != clinical.shape or freqs.shape != watch.shape:
        raise ValueError("frequency, clinical amplitude and watch amplitude must align")
    if freqs.size < 2 or np.any(np.diff(freqs) <= 0):
        raise ValueError("frequencies must be strictly increasing")
    if np.any(clinical <= 0) or np.any(watch < 0) or not np.isfinite(clinical).all():
        raise ValueError("clinical amplitude must be positive; watch amplitude must be finite and non-negative")
    magnitude = watch / clinical
    gain = float(np.median(magnitude))
    st_error = None
    if st_clinical_mv is not None and st_watch_mv is not None:
        st_error = float(st_watch_mv) - float(st_clinical_mv)
    return WatchResponse(name=name, gain=gain, freqs_hz=freqs, magnitude=magnitude,
                         st_error_mv=st_error)


def apply_response(x: np.ndarray, fs: float, response: WatchResponse) -> np.ndarray:
    """Apply a fitted magnitude response. ``x`` is (..., time), in mV."""
    x = np.asarray(x, dtype=float)
    if fs <= 0:
        raise ValueError("sampling rate must be positive")
    n = x.shape[-1]
    spec = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.interp(freqs, response.freqs_hz, response.magnitude,
                    left=response.magnitude[0], right=response.magnitude[-1])
    out = np.fft.irfft(spec * mag, n=n, axis=-1)
    return out


def augment_lead(x: np.ndarray, fs: float, response: WatchResponse,
                 gain_jitter: float = 0.0, rng: np.random.Generator | None = None) -> np.ndarray:
    """Training augmentation: the fitted response, with an optional gain draw.

    ``gain_jitter`` is the half-width of a uniform multiplier around 1. It is
    zero in evaluation. The jitter is recorded by the caller; this function
    does not hide a random state.
    """
    y = apply_response(x, fs, response)
    if gain_jitter < 0:
        raise ValueError("gain jitter must be non-negative")
    if gain_jitter == 0:
        return y
    rng = rng if rng is not None else np.random.default_rng(0)
    scale = float(rng.uniform(1.0 - gain_jitter, 1.0 + gain_jitter))
    return y * scale
