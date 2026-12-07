"""Guard rails for the shared beat-measurement path and the MDD construction.

The recording path and the half-split path must agree exactly on the same median
beat; if they ever diverge, the measurement ruler has two definitions and every
effect size in the paper becomes debatable.
"""

from __future__ import annotations

import numpy as np

from medrescope.morphology.features import (
    build_median_beat,
    detect_rpeaks,
    measure_median_beats,
    measure_morphology,
)
from medrescope.morphology.mdd import HalfSplitResult, half_split, summarise
from synth import synth_leads

NAMES = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]


def test_median_beat_path_reproduces_recording_path(analytic_cfg):
    x, _ = synth_leads(st_mv=0.10, t_mv=-0.30, noise_mv=0.002, seed=5)
    full = measure_morphology(x[None], 100.0, NAMES, analytic_cfg)

    peaks = detect_rpeaks(x[0], 100.0, analytic_cfg)
    med_ref, used, _ = build_median_beat(x, peaks, 100.0, -300, 500, 0.2, 3)
    med, used_sig, _ = build_median_beat(x, used, 100.0, -300, 500, 0.2, 3)

    half = measure_median_beats(med[None], 100.0, NAMES, analytic_cfg,
                                reference=med_ref[None])
    for field in ("st_j", "st60", "st40", "t_amp", "qrs_amp", "r_amp", "baseline"):
        assert np.allclose(getattr(full, field), getattr(half, field),
                           equal_nan=True), field
    assert np.allclose(full.j_point_ms, half.j_point_ms, equal_nan=True)
    assert np.allclose(full.qrs_duration_ms, half.qrs_duration_ms, equal_nan=True)
    assert np.array_equal(full.t_polarity, half.t_polarity)


def test_half_split_is_quiet_on_identical_beats(analytic_cfg):
    """Synthetic beats are identical, so two halves must agree to the noise floor."""
    x, _ = synth_leads(st_mv=0.08, t_mv=0.25, noise_mv=0.001, seed=7)
    r = half_split(x, 100.0, NAMES, analytic_cfg, seed=3)
    assert r.ok, r.reason
    assert np.nanmax(r.st_abs_diff) < 0.005
    assert np.nanmax(np.abs(r.qrs_ratio - 1.0)) < 0.05
    assert r.jitter_ms <= 30.0


def test_half_split_fails_loudly_instead_of_imputing(analytic_cfg):
    x = np.zeros((8, 1000))
    r = half_split(x, 100.0, NAMES, analytic_cfg)
    assert not r.ok
    assert r.reason in {"too_few_beats", "delineation_failed"}
    assert np.all(np.isnan(r.st_abs_diff))


def test_summarise_uses_percentiles_not_means():
    def mk(v):
        return HalfSplitResult(True, "", 10, np.array([v] * 8, float),
                               np.array([0.0] * 8), np.array([1.0 + v] * 8),
                               1.0, 90.0)

    values = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
    s = summarise([mk(v) for v in values])
    assert s["n_ok"] == 10
    assert abs(s["st_abs_mean_median"] - 0.055) < 1e-9
    assert 0.09 < s["st_abs_mean_p95"] <= 0.10 + 1e-9
    assert s["st_abs_mean_p95"] >= s["st_abs_mean_median"]
