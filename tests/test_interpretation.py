"""The statement ruler: thresholds, contiguity, and the 100 Hz refusal.

These are the tests that decide whether a voltage may be turned into a clinical
statement. Pipeline glue is not tested here.
"""

from __future__ import annotations

import numpy as np
import pytest

from medrescope.morphology.features import (
    STANDARD_12,
    MorphologyResult,
    expand_standard_12,
    measure_morphology,
)
from medrescope.morphology.interpretation import discordance, interpret
from synth import synth_leads

NAMES8 = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]


def _blank(n=1, fs=500.0):
    L = len(STANDARD_12)
    z = np.zeros((n, L))
    return MorphologyResult(
        lead_names=list(STANDARD_12),
        fs=fs,
        st_j=z.copy(),
        st60=z.copy(),
        st40=z.copy(),
        t_amp=np.full((n, L), 0.3),
        t_polarity=np.ones((n, L), dtype=int),
        qrs_amp=np.full((n, L), 1.2),
        r_amp=np.full((n, L), 1.0),
        baseline=z.copy(),
        qrs_onset_ms=np.full(n, -40.0),
        j_point_ms=np.full(n, 40.0),
        qrs_duration_ms=np.full(n, 80.0),
        n_beats=np.full(n, 8),
        beat_valid=np.ones(n, dtype=bool),
        delineation_ok=np.ones(n, dtype=bool),
        s_depth_mv=np.full((n, L), 0.4),
        q_dur_ms=np.zeros((n, L)),
        q_depth_mv=np.zeros((n, L)),
        qs=np.zeros((n, L), dtype=bool),
    )


def _set(morph, lead, **fields):
    i = morph.lead_names.index(lead)
    for name, value in fields.items():
        getattr(morph, name)[0, i] = value
    return morph


def test_refuses_100hz(analytic_cfg):
    with pytest.raises(ValueError, match="250"):
        interpret(_blank(fs=100.0), age=50, sex=0, cfg=analytic_cfg)


def test_normal_blank_has_no_statement(analytic_cfg):
    call = interpret(_blank(), age=55, sex="male", cfg=analytic_cfg)[0]
    for name in ("st_elevation", "st_depression", "t_wave_inversion", "pathological_q",
                 "wide_qrs", "left_ventricular_hypertrophy", "poor_r_wave_progression"):
        assert call.present(name) is False, name


def test_st_elevation_needs_two_contiguous_leads(analytic_cfg):
    one = _set(_blank(), "II", st_j=0.15, st60=0.15)
    assert interpret(one, 55, "male", analytic_cfg)[0].present("st_elevation") is False
    two = _set(one, "aVF", st_j=0.15, st60=0.15)
    call = interpret(two, 55, "male", analytic_cfg)[0]
    assert call.present("st_elevation") is True
    assert call.statements["st_elevation"].territories["inferior"] is True
    assert call.statements["st_elevation"].territories["anteroseptal"] is False


def test_v2_v3_thresholds_depend_on_age_and_sex(analytic_cfg):
    morph = _set(_set(_blank(), "V2", st_j=0.21), "V3", st_j=0.21)
    assert interpret(morph, 50, 0, analytic_cfg)[0].present("st_elevation") is True
    assert interpret(morph, 30, 0, analytic_cfg)[0].present("st_elevation") is False
    woman = _set(_set(_blank(), "V2", st_j=0.16), "V3", st_j=0.16)
    assert interpret(woman, 50, 1, analytic_cfg)[0].present("st_elevation") is True
    missing = _set(_set(_blank(), "V2", st_j=0.22), "V3", st_j=0.22)
    call = interpret(missing, None, None, analytic_cfg)[0]
    assert call.present("st_elevation") is False
    assert "conservative" in call.threshold_note


def test_st_depression_rejects_upsloping(analytic_cfg):
    flat = _set(_set(_blank(), "V5", st_j=-0.08, st60=-0.08), "V6", st_j=-0.08, st60=-0.09)
    assert interpret(flat, 60, "female", analytic_cfg)[0].present("st_depression") is True
    up = _set(_set(_blank(), "V5", st_j=-0.08, st60=0.02), "V6", st_j=-0.08, st60=0.02)
    assert interpret(up, 60, "female", analytic_cfg)[0].present("st_depression") is False


def test_t_inversion_requires_dominant_r_and_depth(analytic_cfg):
    hit = _blank()
    for lead in ("V5", "V6"):
        _set(hit, lead, t_amp=-0.15, r_amp=1.0, s_depth_mv=0.3)
    assert interpret(hit, 60, "male", analytic_cfg)[0].present("t_wave_inversion") is True
    shallow = _blank()
    for lead in ("V5", "V6"):
        _set(shallow, lead, t_amp=-0.08, r_amp=1.0, s_depth_mv=0.3)
    assert interpret(shallow, 60, "male", analytic_cfg)[0].present("t_wave_inversion") is False
    s_dom = _blank()
    for lead in ("V5", "V6"):
        _set(s_dom, lead, t_amp=-0.20, r_amp=0.2, s_depth_mv=0.8)
    assert interpret(s_dom, 60, "male", analytic_cfg)[0].present("t_wave_inversion") is False


def test_pathological_q_rules(analytic_cfg):
    v = _blank()
    _set(v, "V2", q_dur_ms=25, q_depth_mv=0.05)
    _set(v, "V3", q_dur_ms=22, q_depth_mv=0.04)
    assert interpret(v, 60, "male", analytic_cfg)[0].present("pathological_q") is True
    short = _blank()
    _set(short, "II", q_dur_ms=25, q_depth_mv=0.20)
    _set(short, "aVF", q_dur_ms=25, q_depth_mv=0.20)
    assert interpret(short, 60, "male", analytic_cfg)[0].present("pathological_q") is False
    deep = _blank()
    _set(deep, "II", q_dur_ms=40, q_depth_mv=0.15)
    _set(deep, "aVF", q_dur_ms=36, q_depth_mv=0.12)
    assert interpret(deep, 60, "male", analytic_cfg)[0].present("pathological_q") is True
    qs = _blank()
    _set(qs, "V2", qs=True, q_dur_ms=80, q_depth_mv=0.4)
    _set(qs, "V3", qs=True, q_dur_ms=80, q_depth_mv=0.4)
    assert interpret(qs, 60, "male", analytic_cfg)[0].present("pathological_q") is True


def test_wide_qrs_lvh_and_poor_r(analytic_cfg):
    wide = _blank()
    wide.qrs_duration_ms[0] = 140
    call = interpret(wide, 70, "male", analytic_cfg)[0]
    assert call.present("wide_qrs") is True
    lvh = _blank()
    _set(lvh, "V1", s_depth_mv=2.0)
    _set(lvh, "V5", r_amp=1.6)
    _set(lvh, "V6", r_amp=1.2)
    assert interpret(lvh, 70, "male", analytic_cfg)[0].present("left_ventricular_hypertrophy") is True
    _set(lvh, "V5", r_amp=1.0)
    assert interpret(lvh, 70, "male", analytic_cfg)[0].present("left_ventricular_hypertrophy") is False
    poor = _blank()
    _set(poor, "V3", r_amp=0.2)
    assert interpret(poor, 70, "male", analytic_cfg)[0].present("poor_r_wave_progression") is True


def test_unmeasurable_is_not_absent(analytic_cfg):
    morph = _blank()
    morph.st_j[:] = np.nan
    morph.st60[:] = np.nan
    assert interpret(morph, 50, "male", analytic_cfg)[0].present("st_elevation") is None


def test_error_rates_ignore_unmeasured_statements():
    from medrescope.morphology.interpretation import statement_error_rates

    real = np.array([False, False, True, True])
    gen = np.array([True, False, False, True])
    ok = np.array([True, True, True, False])
    rates = statement_error_rates(real, gen, ok)
    assert rates["n"] == 3
    assert rates["fabricated"] == pytest.approx(1 / 3)
    assert rates["masked"] == pytest.approx(1 / 3)
    empty = statement_error_rates(real, gen, np.zeros(4, dtype=bool))
    assert empty["n"] == 0 and np.isnan(empty["fabricated"])


def test_discordance_labels(analytic_cfg):
    real = interpret(_blank(), 50, "male", analytic_cfg)[0]
    gen_morph = _set(_set(_blank(), "II", st_j=0.2, st60=0.2), "III", st_j=0.2, st60=0.2)
    gen = interpret(gen_morph, 50, "male", analytic_cfg)[0]
    d = discordance(real, gen)
    assert d["st_elevation"] == "fabricated"
    assert d["wide_qrs"] == "concordant"
    broken = _blank()
    broken.st_j[:] = np.nan
    broken.st60[:] = np.nan
    missing = interpret(broken, 50, "male", analytic_cfg)[0]
    assert discordance(real, missing)["st_elevation"] == "unassessable"


def test_derived_limb_leads_match_einthoven():
    x = np.zeros((1, 8, 4))
    x[0, 0] = [1, 1, 1, 1]       # I
    x[0, 1] = [2, 2, 2, 2]       # II
    out, names = expand_standard_12(x, NAMES8)
    assert names[2:6] == ["III", "aVR", "aVL", "aVF"]
    assert np.allclose(out[0, 2], 1)          # III = II - I
    assert np.allclose(out[0, 3], -1.5)       # aVR
    assert np.allclose(out[0, 4], 0)          # aVL = I - II/2
    assert np.allclose(out[0, 5], 1.5)        # aVF


def test_synthetic_500hz_measurement_feeds_the_statement(analytic_cfg):
    """The statement layer reads the same 500 Hz measurement the cohorts will use.

    The synthetic ST plateau starts after the QRS, so the J-point sample can sit
    on the upslope. The test therefore checks two things: a flat recording is not
    called elevated, and writing a known J-point elevation onto the measured
    inferior leads — without rebuilding the result by hand — is called elevated.
    """
    quiet, _ = synth_leads(fs=500.0, st_mv=0.0, t_mv=0.25, noise_mv=0.002, seed=5)
    q12, names = expand_standard_12(quiet[None], NAMES8)
    measured = measure_morphology(q12, 500.0, names, analytic_cfg)
    assert measured.fs == 500.0 and measured.delineation_ok[0]
    assert measured.q_dur_ms is not None and measured.s_depth_mv is not None
    assert interpret(measured, age=55, sex=0, cfg=analytic_cfg)[0].present("st_elevation") is False
    for lead in ("II", "aVF"):
        measured.st_j[0, names.index(lead)] = 0.15
        measured.st60[0, names.index(lead)] = 0.15
    assert interpret(measured, age=55, sex=0, cfg=analytic_cfg)[0].present("st_elevation") is True
