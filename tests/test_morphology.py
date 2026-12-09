"""Validation of the measurement ruler on synthetic signals with known truth.

These are the tests that decide whether the morphology module may be used at all.
"""

from __future__ import annotations

import numpy as np
import pytest

from medrescope.morphology.features import (
    build_median_beat,
    detect_rpeaks,
    expand_derived_leads,
    measure_morphology,
)
from synth import synth_leads


def _measure(x, cfg, fs=100.0, names=None):
    names = names or ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    return measure_morphology(x[None, ...], fs, names, cfg)


def test_rpeaks_are_detected_on_lead_i(analytic_cfg):
    x, truth = synth_leads(hr=60)
    peaks = detect_rpeaks(x[0], 100.0, analytic_cfg)
    assert peaks.size == len(truth["r_times_s"])
    expected = (np.asarray(truth["r_times_s"]) * 100).astype(int)
    assert np.max(np.abs(peaks - expected)) <= 4  # <= 40 ms


def test_median_beat_geometry(analytic_cfg):
    x, _ = synth_leads(hr=60)
    peaks = detect_rpeaks(x[0], 100.0, analytic_cfg)
    med, used, rr = build_median_beat(x, peaks, 100.0, -300, 500, 0.2, 3)
    assert med.shape == (8, 81)
    assert rr == 100
    # only beats whose whole window fits and that have a valid RR on both sides
    assert 5 <= used.size <= peaks.size
    assert set(used.tolist()).issubset(set(peaks.tolist()))


@pytest.mark.parametrize("st_mv", [0.0, 0.05, -0.05, 0.10, -0.10, 0.20])
def test_st_level_recovered(analytic_cfg, st_mv):
    x, truth = synth_leads(st_mv=st_mv, t_mv=0.25, noise_mv=0.002)
    res = _measure(x, analytic_cfg)
    assert res.beat_valid.all()
    assert res.delineation_ok.all()
    est = res.st60[0, 1]  # lead II
    assert abs(est - st_mv) <= 0.02, f"ST {st_mv} measured {est}"


@pytest.mark.parametrize("t_mv", [-0.35, -0.15, 0.15, 0.35])
def test_t_amplitude_and_polarity(analytic_cfg, t_mv):
    x, _ = synth_leads(st_mv=0.0, t_mv=t_mv, noise_mv=0.002)
    res = _measure(x, analytic_cfg)
    est = res.t_amp[0, 2]
    assert abs(est - t_mv) <= 0.05, f"T {t_mv} measured {est}"
    assert res.t_polarity[0, 2] == int(np.sign(t_mv))


def test_flat_t_wave_enters_deadband(analytic_cfg):
    x, _ = synth_leads(t_mv=0.02, st_mv=0.0, noise_mv=0.001)
    res = _measure(x, analytic_cfg)
    assert res.t_polarity[0, 2] == 0


def test_qrs_amplitude_not_truncated(analytic_cfg):
    x, truth = synth_leads(qrs_mv=1.0, qrs_sigma_ms=12, noise_mv=0.002)
    res = _measure(x, analytic_cfg)
    est = res.qrs_amp[0, 1]
    assert 1.2 <= est <= 1.7, f"QRS p2p measured {est}, truth ~{truth['qrs_p2p_mv']}"


def test_wide_qrs_duration(analytic_cfg):
    x, _ = synth_leads(qrs_mv=0.8, qrs_sigma_ms=22, noise_mv=0.002)
    res = _measure(x, analytic_cfg)
    dur = res.qrs_duration_ms[0]
    assert dur >= 110, f"wide QRS measured as {dur} ms"


def test_narrow_qrs_duration(analytic_cfg):
    x, _ = synth_leads(qrs_mv=1.0, qrs_sigma_ms=10, noise_mv=0.002)
    res = _measure(x, analytic_cfg)
    dur = res.qrs_duration_ms[0]
    assert 40 <= dur <= 120, f"narrow QRS measured as {dur} ms"


def test_fiducials_shared_with_generated_waveform(analytic_cfg):
    """Generated waveform is measured at the real signal's landmarks."""
    real, _ = synth_leads(st_mv=0.10, t_mv=0.30, seed=1)
    gen, _ = synth_leads(st_mv=0.0, t_mv=0.10, seed=2)
    a = measure_morphology(real[None], 100.0, ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"], analytic_cfg)
    b = measure_morphology(gen[None], 100.0, ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"],
                           analytic_cfg, fiducials_from=real[None])
    assert np.allclose(a.qrs_onset_ms, b.qrs_onset_ms, equal_nan=True)
    assert np.allclose(a.j_point_ms, b.j_point_ms, equal_nan=True)
    # the measured difference must reflect the injected difference
    assert abs(b.st60[0, 1] - a.st60[0, 1]) > 0.06


def test_negative_qrs_polarity_handled(analytic_cfg):
    x, _ = synth_leads(qrs_mv=-1.0, st_mv=0.0, t_mv=0.2, noise_mv=0.002)
    res = _measure(x, analytic_cfg)
    assert res.beat_valid.all()


def test_derived_leads():
    x = np.zeros((1, 2, 5))
    x[0, 0] = [1, 2, 3, 4, 5]
    x[0, 1] = [2, 4, 6, 8, 10]
    out, names = expand_derived_leads(x, ["I", "II"])
    assert names == ["I", "II", "III", "aVF"]
    assert np.allclose(out[0, 2], np.array([1, 2, 3, 4, 5]))
    assert np.allclose(out[0, 3], np.array([1.5, 3, 4.5, 6, 7.5]))


def test_multilead_delineation_captures_wide_precordial_qrs_and_clean_st_j(base_cfg):
    fs = 500.0
    leads12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    W = 401
    r = 150
    t_ms = (np.arange(W) - r) * 1000.0 / fs
    beat = np.zeros((12, W), dtype=float)
    # Narrow QRS in Lead I (sigma=8 ms), wide slurred 140 ms QRS in V1-V4 (late S/R' to +75 ms)
    beat[0] = 1.0 * np.exp(-0.5 * (t_ms / 8.0) ** 2)
    for li in range(6, 10):  # V1-V4
        beat[li] = (
            1.4 * np.exp(-0.5 * ((t_ms + 30.0) / 14.0) ** 2)
            - 1.1 * np.exp(-0.5 * ((t_ms - 35.0) / 16.0) ** 2)
        )
    from medrescope.morphology.features import measure_median_beats

    res = measure_median_beats(beat[None, ...], fs, leads12, base_cfg)
    assert res.delineation_ok[0]
    assert res.qrs_duration_ms[0] >= 120.0, f"expected wide global QRS >=120ms, got {res.qrs_duration_ms[0]}"
    assert np.all(np.abs(res.st_j[0, 6:10]) < 0.02), f"st_j leaked terminal QRS: {res.st_j[0, 6:10]}"
