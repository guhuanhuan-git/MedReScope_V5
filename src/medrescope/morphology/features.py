"""Canonical morphology measurement -- the single implementation for the study.

Design contract (see analysis_plan and docs/DEFINITIONS.md):

1. R peaks are detected on the real Lead I with a mature detector. Negative QRS
   complexes are handled by the detector's polarity search, not by taking
   ``abs(lead)``, which would lock onto S or T waves (fixes M1/M3).
2. A median beat is built on the real signal.
3. Fiducials (QRS onset, J point, T end) are delineated on the REAL median beat
   and reused for the generated waveform. The measurement therefore asks
   "is the voltage at the same instant recovered?", not "does the generated
   waveform contain a QRS anywhere".
4. Amplitudes are measured on each signal against that signal's own
   isoelectric baseline (PQ junction by default).
5. ST level is J and J+60 ms (J+40 ms reported for HR > 100 bpm), never a fixed
   R+60 ms offset (fixes M1).
6. QRS amplitude spans QRS onset -> J point, so wide QRS complexes are not
   truncated (fixes M1).
7. Every feature carries a validity flag; failures are counted, never imputed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

try:  # optional, used when available and selected in config
    import neurokit2 as _nk
except Exception:  # pragma: no cover - optional dependency
    _nk = None


# --------------------------------------------------------------------------
# result container
# --------------------------------------------------------------------------
@dataclass
class MorphologyResult:
    lead_names: List[str]
    fs: float
    st_j: np.ndarray          # (n, L) mV, J point relative to baseline
    st60: np.ndarray          # (n, L) mV, J+60 ms
    st40: np.ndarray          # (n, L) mV, J+40 ms
    t_amp: np.ndarray         # (n, L) mV, signed
    t_polarity: np.ndarray    # (n, L) in {-1, 0, 1}; 0 == flat deadband
    qrs_amp: np.ndarray       # (n, L) mV peak-to-peak across QRS onset..J
    r_amp: np.ndarray         # (n, L) mV, positive R deflection
    baseline: np.ndarray      # (n, L) mV
    qrs_onset_ms: np.ndarray  # (n,) relative to R
    j_point_ms: np.ndarray    # (n,) relative to R
    qrs_duration_ms: np.ndarray
    n_beats: np.ndarray
    beat_valid: np.ndarray    # (n,) bool
    delineation_ok: np.ndarray
    rpeak_methods: np.ndarray = field(default_factory=lambda: np.array([], dtype=object))
    median_beats: np.ndarray = field(default=None, repr=False)  # (n, L, W)
    s_depth_mv: np.ndarray = None   # (n, L) mV, S depth below baseline (>=0)
    q_dur_ms: np.ndarray = None     # (n, L) ms, initial Q; 0 if none
    q_depth_mv: np.ndarray = None   # (n, L) mV, Q depth below baseline
    qs: np.ndarray = None           # (n, L) bool, QS complex (no R)

    def subset(self, idx: np.ndarray) -> "MorphologyResult":
        idx = np.asarray(idx)
        return MorphologyResult(
            lead_names=self.lead_names,
            fs=self.fs,
            st_j=self.st_j[idx],
            st60=self.st60[idx],
            st40=self.st40[idx],
            t_amp=self.t_amp[idx],
            t_polarity=self.t_polarity[idx],
            qrs_amp=self.qrs_amp[idx],
            r_amp=self.r_amp[idx],
            s_depth_mv=None if self.s_depth_mv is None else self.s_depth_mv[idx],
            q_dur_ms=None if self.q_dur_ms is None else self.q_dur_ms[idx],
            q_depth_mv=None if self.q_depth_mv is None else self.q_depth_mv[idx],
            qs=None if self.qs is None else self.qs[idx],
            baseline=self.baseline[idx],
            qrs_onset_ms=self.qrs_onset_ms[idx],
            j_point_ms=self.j_point_ms[idx],
            qrs_duration_ms=self.qrs_duration_ms[idx],
            n_beats=self.n_beats[idx],
            beat_valid=self.beat_valid[idx],
            delineation_ok=self.delineation_ok[idx],
            rpeak_methods=self.rpeak_methods[idx] if self.rpeak_methods.size else self.rpeak_methods,
            median_beats=None if self.median_beats is None else self.median_beats[idx],
        )


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _ms(fs: float, x: float) -> int:
    return int(round(x * fs / 1000.0))


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    win = max(1, int(win))
    if win == 1:
        return x
    kernel = np.ones(win, dtype=float) / win
    return np.convolve(x, kernel, mode="same")


def expand_derived_leads(x: np.ndarray, names: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """Add III and aVF from I and II. ``x`` is (n, L, T)."""
    names = list(names)
    if not {"I", "II"}.issubset(names):
        raise ValueError("derived leads require I and II")
    i, ii = names.index("I"), names.index("II")
    extra, extra_names = [], []
    if "III" not in names:
        extra.append(x[:, ii, :] - x[:, i, :])
        extra_names.append("III")
    if "aVF" not in names:
        extra.append(x[:, ii, :] - 0.5 * x[:, i, :])
        extra_names.append("aVF")
    if not extra:
        return x, names
    return np.concatenate([x, np.stack(extra, axis=1)], axis=1), names + extra_names


STANDARD_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def expand_standard_12(x: np.ndarray, names: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    """Build the 12 standard leads from the 8 independent ones.

    Limb leads are always recomputed from I and II (Einthoven / Goldberger),
    so a stored III cannot disagree with the formula used for interpretation.
    ``x`` is (n, L, T).
    """
    names = list(names)
    if not {"I", "II", "V1", "V2", "V3", "V4", "V5", "V6"}.issubset(names):
        raise ValueError(f"standard 12 leads need I, II and V1-V6; got {names}")
    i, ii = names.index("I"), names.index("II")
    lead_i, lead_ii = x[:, i, :], x[:, ii, :]
    derived = {
        "I": lead_i,
        "II": lead_ii,
        "III": lead_ii - lead_i,
        "aVR": -(lead_i + lead_ii) / 2.0,
        "aVL": lead_i - 0.5 * lead_ii,
        "aVF": lead_ii - 0.5 * lead_i,
    }
    cols = []
    for name in STANDARD_12:
        if name in derived:
            cols.append(derived[name])
        else:
            cols.append(x[:, names.index(name), :])
    return np.stack(cols, axis=1), list(STANDARD_12)


# --------------------------------------------------------------------------
# R peak detection
# --------------------------------------------------------------------------
def detect_rpeaks(lead: np.ndarray, fs: float, cfg, analytic_fallback: bool = True) -> np.ndarray:
    """Detect R peaks on a single lead; see :func:`detect_rpeaks_with_meta`."""
    peaks, _ = detect_rpeaks_with_meta(lead, fs, cfg, analytic_fallback=analytic_fallback)
    return peaks


def detect_rpeaks_with_meta(lead: np.ndarray, fs: float, cfg,
                            analytic_fallback: bool = True) -> Tuple[np.ndarray, str]:
    """Detect R peaks on a single lead without ever picking on ``abs(signal)``.

    Candidate peak sets are produced by the configured method (both polarities)
    and by the built-in analytic detector. They are scored on physiological
    plausibility -- heart rate within 30-220 bpm, no implausibly short RR, and a
    regular RR series -- and the best one wins. A single detector silently
    producing T-wave peaks is exactly how a morphology study goes wrong.
    """
    method = cfg.get("morphology.rpeak.method")
    refine = _ms(fs, cfg.get("morphology.rpeak.refine_ms"))
    candidates: list[tuple[np.ndarray, str]] = []

    if method == "neurokit2" and _nk is not None:
        for trail, label in ((np.asarray(lead, float), "neurokit2"),
                             (-np.asarray(lead, float), "neurokit2_inverted")):
            try:
                _, info = _nk.ecg_peaks(trail, sampling_rate=fs, method="pantompkins1985")
                peaks = np.asarray(info["ECG_R_Peaks"], dtype=int)
            except Exception:
                peaks = np.asarray([], dtype=int)
            if peaks.size >= 2:
                candidates.append((peaks, label))

    if analytic_fallback:
        ap = _analytic_peaks(lead, fs, refine)
        if ap.size >= 2:
            candidates.append((ap, "analytic"))

    if not candidates:
        if not analytic_fallback:
            raise RuntimeError("R peak detection failed and analytic fallback disabled")
        return np.array([], dtype=int), "failed"

    scored = [(_rr_score(c, fs), c, label) for c, label in candidates]
    score, best, label = min(scored, key=lambda t: t[0])
    if not np.isfinite(score):
        best, label = max(candidates, key=lambda t: t[0].size)[0], "implausible"
    return _refine_peaks(lead, best, refine), label


def _rr_score(peaks: np.ndarray, fs: float) -> float:
    """Plausibility score: lower is better.

    Uses the *fraction* of outlying RR intervals rather than their median
    deviation, because a single spurious peak next to a real one leaves the
    median deviation untouched while creating two impossible intervals.
    """
    if peaks.size < 3:
        return np.inf
    rr = np.diff(peaks).astype(float) / fs
    med = float(np.median(rr))
    if med <= 0:
        return np.inf
    hr = 60.0 / med
    if not (30.0 <= hr <= 220.0):
        return np.inf
    dev = np.abs(rr - med) / med
    frac_outlier = float(np.mean(dev > 0.20))
    frac_short = float(np.mean(rr < 0.25))
    return 5.0 * frac_outlier + 10.0 * frac_short + (2.0 if (hr > 200.0 or hr < 40.0) else 0.0)


def _refine_peaks(lead: np.ndarray, peaks: np.ndarray, refine: int) -> np.ndarray:
    out = []
    for p in peaks:
        lo, hi = max(0, p - refine), min(len(lead), p + refine + 1)
        seg = lead[lo:hi]
        if seg.size == 0:
            continue
        out.append(lo + int(np.argmax(np.abs(seg))))
    return np.unique(np.asarray(out, dtype=int))


def _analytic_peaks(lead: np.ndarray, fs: float, refine: int) -> np.ndarray:
    """Pan-Tompkins style detector on the derivative energy (polarity agnostic)."""
    from scipy.signal import butter, filtfilt, find_peaks

    x = np.asarray(lead, dtype=float)
    x = x - np.median(x)
    lo, hi = 5.0, min(15.0, 0.45 * fs)
    b, a = butter(2, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    f = filtfilt(b, a, x)
    d = np.gradient(f)
    energy = _smooth(d ** 2, _ms(fs, 120))
    if not np.isfinite(energy).all() or energy.max() <= 0:
        return np.array([], dtype=int)
    height = 0.30 * float(np.percentile(energy, 99))
    peaks, _ = find_peaks(energy, distance=_ms(fs, 250), height=height, prominence=height * 0.5)
    return _refine_peaks(x, peaks, refine)


# --------------------------------------------------------------------------
# median beat
# --------------------------------------------------------------------------
def build_median_beat(
    x: np.ndarray,
    peaks: np.ndarray,
    fs: float,
    pre_ms: float,
    post_ms: float,
    rr_outlier_fraction: float = 0.20,
    min_beats: int = 3,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return (median_beat, used_peaks, rr_samples). ``x`` is (L, T)."""
    pre, post = _ms(fs, -pre_ms), _ms(fs, post_ms)
    n = x.shape[1]
    keep = [p for p in peaks if p - pre >= 0 and p + post < n]
    if len(keep) < 2:
        return np.zeros((x.shape[0], pre + post + 1), dtype=float), np.array([], dtype=int), 0
    keep = np.asarray(keep, dtype=int)
    rr = np.diff(keep)
    med_rr = float(np.median(rr)) if rr.size else float("nan")
    interior = []
    for k in range(1, len(keep) - 1):
        if abs(rr[k - 1] - med_rr) <= rr_outlier_fraction * med_rr and abs(rr[k] - med_rr) <= rr_outlier_fraction * med_rr:
            interior.append(keep[k])
    if len(interior) < min_beats:
        interior = list(keep)
    used = np.asarray(interior, dtype=int)
    segments = np.stack([x[:, p - pre : p + post + 1] for p in used], axis=0)
    med = np.median(segments, axis=0)
    return med, used, int(med_rr)


# --------------------------------------------------------------------------
# delineation
# --------------------------------------------------------------------------
@dataclass
class Landmarks:
    r: int
    qrs_onset: int
    j_point: int
    t_end: int
    ok: bool


def _walk_edge(d: np.ndarray, start: int, direction: int, thr: float, sustain: int, limit: int) -> int:
    """Find the boundary of a steep limb.

    Phase 1 leaves ``start`` (normally the R apex, where the derivative is ~0)
    until the steep limb is entered. Phase 2 walks on until |d| stays below
    ``thr`` for ``sustain`` consecutive samples and returns the last
    below-threshold index adjacent to the steep limb.
    """
    i = start
    steps = 0
    entered = False
    while 0 <= i < d.size and steps <= limit:
        if abs(d[i]) >= thr:
            entered = True
            break
        i += direction
        steps += 1
    if not entered:
        return int(np.clip(i, 0, d.size - 1))

    below = 0
    while 0 <= i < d.size and steps <= 2 * limit:
        if abs(d[i]) < thr:
            below += 1
            if below >= sustain:
                return int(np.clip(i - direction * (below - 1), 0, d.size - 1))
        else:
            below = 0
        i += direction
        steps += 1
    return int(np.clip(i, 0, d.size - 1))


def delineate_median_beat(beat: np.ndarray, r: int, fs: float, cfg) -> Landmarks:
    """Delineate global QRS onset, J point and T end on a 1D (W,) or 2D (L, W) median beat."""
    x = np.asarray(beat, dtype=float)
    if x.ndim not in (1, 2):
        raise ValueError(f"beat must be 1D or 2D; got {x.shape}")
    W = x.shape[-1]
    method = cfg.get("morphology.delineate.method")
    max_qrs = _ms(fs, cfg.get("morphology.delineate.max_qrs_ms"))
    sustain = max(1, _ms(fs, cfg.get("morphology.delineate.sustain_ms")))

    if method == "neurokit2" and _nk is not None:
        lm = _delineate_nk(x, r, fs, max_qrs)
        if lm is not None:
            return lm

    lead_w = max(1, _ms(fs, cfg.get("morphology.delineate.lead_smooth_ms", 6)))
    sv_w = max(1, _ms(fs, cfg.get("morphology.delineate.sv_smooth_ms", 10)))
    if x.ndim == 2:
        sm = np.stack([_smooth(row, lead_w) for row in x], axis=0)
        dx = np.gradient(sm, axis=-1)
        sv_raw = np.sqrt(np.nanmean(dx ** 2, axis=0))
    else:
        sm = _smooth(x, lead_w)
        dx = np.gradient(sm)
        sv_raw = np.abs(dx)
    sv = _smooth(sv_raw, sv_w)
    if not np.isfinite(sv).any():
        return Landmarks(r, r, r, r, ok=False)

    anchor_lo = int(max(0, r - _ms(fs, 50)))
    anchor_hi = int(min(W, r + _ms(fs, 50) + 1))
    seg_anchor = sv[anchor_lo:anchor_hi]
    if seg_anchor.size == 0 or not np.isfinite(seg_anchor).any():
        return Landmarks(r, r, r, r, ok=False)
    r_sv = anchor_lo + int(np.nanargmax(seg_anchor))
    peak = float(sv[r_sv])
    if not np.isfinite(peak) or peak <= 0:
        return Landmarks(r, r, r, r, ok=False)

    base_lo = int(max(0, r - _ms(fs, 220)))
    base_hi = int(max(base_lo + 1, min(W, r - _ms(fs, 120))))
    base_seg = sv[base_lo:base_hi]
    base_sv = float(np.nanpercentile(base_seg, 50)) if (base_seg.size and np.isfinite(base_seg).any()) else 0.0

    mult = float(cfg.get("morphology.delineate.baseline_sv_mult", 2.5))
    thr_on = min(0.25 * peak, max(float(cfg.get("morphology.delineate.qrs_onset_deriv_frac")) * peak, mult * base_sv))
    thr_off = min(0.25 * peak, max(float(cfg.get("morphology.delineate.qrs_offset_deriv_frac")) * peak, mult * base_sv))

    max_half = _ms(fs, 150)
    onset = int(np.clip(_walk_edge(sv, r_sv, -1, thr_on, sustain, max_half), 0, W - 1))
    j = int(np.clip(_walk_edge(sv, r_sv, +1, thr_off, sustain, max_half), 0, W - 1))

    t_start = j + _ms(fs, cfg.get("morphology.t_wave.start_after_j_ms"))
    t_limit = j + _ms(fs, cfg.get("morphology.t_wave.max_end_after_j_ms"))
    t_end = int(min(W - 1, t_limit))
    ok = (j > onset) and ((j - onset) <= max_qrs) and (t_start < t_end)
    return Landmarks(r, onset, j, t_end, ok=ok)


def _delineate_nk(x: np.ndarray, r: int, fs: float, max_qrs: int):
    sig = x[0] if x.ndim == 2 else x
    W = sig.size
    try:
        if W < int(round(4.5 * fs)):
            reps = int(np.ceil(5.0 * fs / W))
            tiled = np.tile(sig, reps)
            rpeaks = np.array([k * W + r for k in range(reps)], dtype=int)
            _, waves = _nk.ecg_delineate(
                tiled, rpeaks=rpeaks, sampling_rate=fs, method="dwt", show=False
            )
            mid_lo = 1
            mid_hi = max(2, reps - 1)
            on_arr = np.asarray(waves.get("ECG_R_Onsets", []), dtype=float)
            off_arr = np.asarray(waves.get("ECG_R_Offsets", []), dtype=float)
            ons = [on_arr[k] - k * W for k in range(mid_lo, min(mid_hi, on_arr.size)) if np.isfinite(on_arr[k])]
            offs = [off_arr[k] - k * W for k in range(mid_lo, min(mid_hi, off_arr.size)) if np.isfinite(off_arr[k])]
            if not ons:
                q_arr = np.asarray(waves.get("ECG_Q_Peaks", []), dtype=float)
                ons = [q_arr[k] - k * W for k in range(mid_lo, min(mid_hi, q_arr.size)) if np.isfinite(q_arr[k])]
            if not offs:
                s_arr = np.asarray(waves.get("ECG_S_Peaks", []), dtype=float)
                offs = [s_arr[k] - k * W for k in range(mid_lo, min(mid_hi, s_arr.size)) if np.isfinite(s_arr[k])]
            on = float(np.median(ons)) if ons else None
            off = float(np.median(offs)) if offs else None
        else:
            _, waves = _nk.ecg_delineate(
                sig, rpeaks=np.array([r]), sampling_rate=fs, method="dwt", show=False
            )
            on = _first_finite(waves.get("ECG_R_Onsets"), waves.get("ECG_Q_Peaks"))
            off = _first_finite(waves.get("ECG_R_Offsets"), waves.get("ECG_S_Peaks"))
    except Exception:
        return None
    try:
        if on is None or off is None:
            return None
        on_i, off_i = int(round(on)), int(round(off))
        if not (0 <= on_i < r < off_i < W) or (off_i - on_i) > max_qrs:
            return None
        t_end = off_i + _ms(fs, 400)
        return Landmarks(r, on_i, off_i, int(min(W - 1, t_end)), ok=True)
    except Exception:
        return None


def _first_finite(*candidates):
    for c in candidates:
        if c is None:
            continue
        arr = np.asarray(c, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size:
            return arr[0]
    return None


# --------------------------------------------------------------------------
# baseline
# --------------------------------------------------------------------------
def _baseline(x: np.ndarray, lm: Landmarks, fs: float, cfg) -> Tuple[float, bool]:
    method = cfg.get("morphology.baseline_method")
    if method == "pr_segment":
        lo = int(max(0, lm.qrs_onset - _ms(fs, 300)))
        hi = int(max(lo + 1, lm.qrs_onset - _ms(fs, 40)))
        seg = x[lo:hi]
        if seg.size >= 3:
            p_off = int(np.argmax(np.abs(seg))) + _ms(fs, 60)
            pr_lo = lo + p_off
            pr_hi = int(lm.qrs_onset - _ms(fs, cfg.get("morphology.pr_segment_pad_ms")))
            if pr_hi - pr_lo >= 2:
                return float(np.mean(x[pr_lo:pr_hi])), True
    a, b = cfg.get("morphology.pq_junction_ms")
    lo = int(lm.qrs_onset - _ms(fs, a))
    hi = int(lm.qrs_onset - _ms(fs, b))
    if lo < 0 or hi <= lo:
        return 0.0, False
    return float(np.mean(x[lo:hi])), True


# --------------------------------------------------------------------------
# beat-level measurement (shared by the recording path and the MDD path)
# --------------------------------------------------------------------------
def _empty_out(n: int, L: int) -> dict:
    return dict(
        st_j=np.full((n, L), np.nan),
        st60=np.full((n, L), np.nan),
        st40=np.full((n, L), np.nan),
        t_amp=np.full((n, L), np.nan),
        t_polarity=np.zeros((n, L), dtype=int),
        qrs_amp=np.full((n, L), np.nan),
        r_amp=np.full((n, L), np.nan),
        s_depth_mv=np.full((n, L), np.nan),
        q_dur_ms=np.full((n, L), np.nan),
        q_depth_mv=np.full((n, L), np.nan),
        qs=np.zeros((n, L), dtype=bool),
        baseline=np.full((n, L), np.nan),
        qrs_onset_ms=np.full(n, np.nan),
        j_point_ms=np.full(n, np.nan),
        qrs_duration_ms=np.full(n, np.nan),
        n_beats=np.zeros(n, dtype=int),
        beat_valid=np.zeros(n, dtype=bool),
        delineation_ok=np.zeros(n, dtype=bool),
    )


def _measure_params(cfg, fs: float) -> dict:
    return dict(
        st_win=_ms(fs, cfg.get("morphology.st.window_ms")),
        j_off=_ms(fs, cfg.get("morphology.st.j_offset_ms")),
        j_win=_ms(fs, cfg.get("morphology.st.j_window_ms", 8)),
        p60=_ms(fs, cfg.get("morphology.st.primary_offset_ms")),
        p40=_ms(fs, cfg.get("morphology.st.secondary_offset_ms")),
        flat=cfg.get("morphology.t_wave.flat_deadband_mv"),
        t_start=_ms(fs, cfg.get("morphology.t_wave.start_after_j_ms")),
        q_deadband=cfg.get("interpretation.q_wave.qs_positive_deadband_mv"),
    )


def _fill_beat(out: dict, k: int, med: np.ndarray, med_ref: np.ndarray, r_pos: int,
               fs: float, cfg, p: dict, fallback_lead: int = 0) -> bool:
    """Delineate and measure one median beat, in place. Returns False if unusable.

    This is the only place where ST/T/QRS are read off a beat. The recording
    path (:func:`measure_morphology`) and the measurement-reproducibility path
    (:func:`measure_median_beats`) both go through it, so a half-beat experiment
    cannot silently use a different definition.
    """
    lm = delineate_median_beat(med_ref, r_pos, fs, cfg)
    if not lm.ok:
        return False
    out["delineation_ok"][k] = True
    out["qrs_onset_ms"][k] = (lm.qrs_onset - r_pos) * 1000.0 / fs
    out["j_point_ms"][k] = (lm.j_point - r_pos) * 1000.0 / fs
    out["qrs_duration_ms"][k] = (lm.j_point - lm.qrs_onset) * 1000.0 / fs

    for li in range(med.shape[0]):
        y = med[li]
        base, base_ok = _baseline(y, lm, fs, cfg)
        if not base_ok:
            continue
        out["baseline"][k, li] = base

        def _mean_at(idx: int) -> float:
            lo = max(0, idx - p["st_win"] // 2)
            hi = min(y.size, idx + p["st_win"] // 2 + 1)
            return float(np.mean(y[lo:hi])) if hi > lo else np.nan

        j = lm.j_point
        j_lo = min(y.size - 1, max(0, j + p["j_off"]))
        j_hi = min(y.size, j_lo + max(1, p["j_win"]) + 1)
        out["st_j"][k, li] = float(np.mean(y[j_lo:j_hi])) - base if j_hi > j_lo else np.nan
        out["st60"][k, li] = _mean_at(j + p["p60"]) - base
        out["st40"][k, li] = _mean_at(j + p["p40"]) - base

        w_lo = int(min(y.size - 1, j + p["t_start"]))
        w_hi = int(min(y.size, lm.t_end + 1))
        if w_hi - w_lo >= 2:
            seg = y[w_lo:w_hi] - base
            amp = float(seg[int(np.argmax(np.abs(seg)))])
            out["t_amp"][k, li] = amp
            out["t_polarity"][k, li] = 0 if abs(amp) < p["flat"] else int(np.sign(amp))

        seg = y[lm.qrs_onset : j + 1]
        if seg.size >= 2:
            rel = seg - base
            out["qrs_amp"][k, li] = float(np.max(seg) - np.min(seg))
            out["r_amp"][k, li] = float(max(0.0, np.max(rel)))
            out["s_depth_mv"][k, li] = float(max(0.0, -np.min(rel)))
            q_dur, q_depth, is_qs = _q_wave(rel, fs, p["q_deadband"])
            out["q_dur_ms"][k, li] = q_dur
            out["q_depth_mv"][k, li] = q_depth
            out["qs"][k, li] = is_qs
    return True


def _q_wave(rel: np.ndarray, fs: float, positive_deadband: float) -> Tuple[float, float, bool]:
    """Initial Q duration and depth on one QRS, relative to the isoelectric line.

    A QS complex (no R above ``positive_deadband``) is reported separately: its
    duration is the whole QRS. A complex that starts positive has no Q.
    """
    if rel.size < 2 or not np.isfinite(rel).all():
        return float("nan"), float("nan"), False
    if float(np.max(rel)) < positive_deadband:
        return (rel.size - 1) * 1000.0 / fs, float(-np.min(rel)), True
    if rel[0] > 0:
        return 0.0, 0.0, False
    i = 0
    while i < rel.size and rel[i] <= 0:
        i += 1
    if i == 0:
        return 0.0, 0.0, False
    q = rel[:i]
    return i * 1000.0 / fs, float(-np.min(q)), False


def measure_median_beats(
    med: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    cfg,
    reference: np.ndarray | None = None,
) -> MorphologyResult:
    """Measure pre-aligned median beats, ``(n, L, W)``, in mV.

    Used by the measurement-reproducibility analysis (MDD): each half of a
    record's beats yields one median beat, and the two are measured with exactly
    the same code that measures real-vs-generated pairs. ``reference`` supplies
    the signal delineated on (defaults to ``med``).
    """
    med = np.asarray(med, dtype=float)
    if med.ndim != 3:
        raise ValueError("median beats must be (n, L, W)")
    n, L, W = med.shape
    lead_names = list(lead_names)
    if reference is None:
        reference = med
    reference = np.asarray(reference, dtype=float)
    if reference.shape != med.shape:
        raise ValueError("reference must match med in shape")

    pre_ms, _ = cfg.get("morphology.median_beat_ms")
    r_pos = int(np.clip(_ms(fs, -pre_ms), 0, W - 1))
    p = _measure_params(cfg, fs)
    out = _empty_out(n, L)
    for k in range(n):
        out["beat_valid"][k] = True
        _fill_beat(out, k, med[k], reference[k], r_pos, fs, cfg, p)

    return MorphologyResult(
        lead_names=lead_names,
        fs=fs,
        rpeak_methods=np.array([""] * n, dtype=object),
        median_beats=med,
        **out,
    )


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
def measure_morphology(
    x: np.ndarray,
    fs: float,
    lead_names: Sequence[str],
    cfg,
    fiducials_from: np.ndarray | None = None,
) -> MorphologyResult:
    """Measure ST/T/QRS on every record.

    Parameters
    ----------
    x : (n, L, T) array in mV
    fiducials_from : optional (n, L, T) reference signal. When given, R peaks and
        delineation are taken from this signal and applied to ``x`` (real vs
        generated comparison at identical instants).
    """
    lead_names = list(lead_names)
    if "I" not in lead_names:
        raise ValueError("Lead I is required for R peak detection")
    x = np.asarray(x, dtype=float)
    n, L, T = x.shape
    ref = x if fiducials_from is None else np.asarray(fiducials_from, dtype=float)
    if ref.shape != x.shape:
        raise ValueError("fiducials_from must match x in shape")

    pre_ms, post_ms = cfg.get("morphology.median_beat_ms")
    rr_frac = cfg.get("qc.rr_outlier_fraction")
    min_beats = cfg.get("qc.min_valid_beats")
    p = _measure_params(cfg, fs)
    i_idx = lead_names.index("I")

    out = _empty_out(n, L)
    med_beats = np.full((n, L, _ms(fs, -pre_ms) + _ms(fs, post_ms) + 1), np.nan)
    rpeak_methods = np.array([""] * n, dtype=object)

    for k in range(n):
        peaks, method_used = detect_rpeaks_with_meta(ref[k, i_idx], fs, cfg)
        rpeak_methods[k] = method_used
        if peaks.size < min_beats:
            continue
        med_ref, used, rr = build_median_beat(
            ref[k], peaks, fs, pre_ms, post_ms, rr_frac, min_beats
        )
        if used.size < min_beats:
            continue
        med, used_sig, _ = build_median_beat(
            x[k], used, fs, pre_ms, post_ms, rr_frac, min_beats
        )
        if used_sig.size < min_beats:
            continue
        r_pos = _ms(fs, -pre_ms)
        out["n_beats"][k] = int(used.size)
        out["beat_valid"][k] = True
        med_beats[k] = med
        _fill_beat(out, k, med, med_ref, r_pos, fs, cfg, p, fallback_lead=i_idx)

    return MorphologyResult(
        lead_names=lead_names,
        fs=fs,
        rpeak_methods=rpeak_methods,
        median_beats=med_beats,
        **out,
    )
