"""Conformal risk control, the add-a-lead rule, and the utility summaries.

The +1/(n+1) correction is the part that is easy to drop and impossible to
notice on a large calibration set. These tests pin it.
"""

from __future__ import annotations

import numpy as np
import pytest

from medrescope.preprocess.watch_transfer import apply_response, fit_response
from medrescope.stats.conformal import (
    apply_certificate,
    calibrate_certificate,
    calibrate_tau,
    certificate_report,
    crc_select,
    prepare_triage_inputs,
    stop_stage,
    uncertainty_score,
)
from medrescope.stats.utility import gap_closure, measurement_gap, misses_per_100, net_benefit

HI = [0.50, 0.70, 0.90]
LO = [0.10, 0.20, 0.40]


def test_zero_loss_is_controlled_once_the_correction_fits():
    losses = np.zeros((19, 3))
    selected = crc_select(losses, 0.10)
    assert selected["controlled"] is True
    assert selected["index"] == 0
    assert selected["bound"][0] == pytest.approx(1.0 / 20.0)


def test_small_calibration_set_does_not_issue_a_certificate():
    losses = np.zeros((8, 3))
    selected = crc_select(losses, 0.10)
    assert selected["controlled"] is False
    assert selected["index"] is None
    assert selected["bound"][0] == pytest.approx(1.0 / 9.0)


def test_reversed_grid_is_an_error():
    losses = np.tile([0.0, 0.2, 0.4], (30, 1))
    with pytest.raises(ValueError, match="increase"):
        crc_select(losses, 0.10)


def test_separated_scores_certify_both_sides():
    y = np.array([True, False] * 40)
    p = y.astype(float)
    ok = np.ones(y.shape, dtype=bool)
    cal = calibrate_certificate(p, y, ok, 0.10, 0.10, HI, LO)
    assert cal["t_hi"] == 0.50
    assert cal["t_lo"] == 0.40
    calls = apply_certificate(p, cal["t_hi"], cal["t_lo"])
    report = certificate_report(calls, y, ok)
    assert report["conditional_false_present"] == 0.0
    assert report["conditional_false_absent"] == 0.0
    assert report["coverage"] == 1.0


def test_uncontrolled_side_abstains():
    y = np.zeros(10, dtype=bool)
    p = np.ones(10)
    ok = np.ones(10, dtype=bool)
    cal = calibrate_certificate(p, y, ok, 0.10, 0.10, HI, LO)
    assert cal["present_controlled"] is False
    assert cal["t_hi"] is None
    assert np.all(apply_certificate(p, cal["t_hi"], cal["t_lo"]) == 0)


def test_overlapping_grids_are_rejected():
    y = np.array([True, False] * 20)
    p = y.astype(float)
    ok = np.ones(y.shape, dtype=bool)
    with pytest.raises(ValueError, match="below"):
        calibrate_certificate(p, y, ok, 0.10, 0.10, [0.40, 0.60], [0.20, 0.50])


def test_stop_stage_escalates_only_while_uncertain():
    scores = np.array([
        [0.2, 0.2, 0.2],
        [0.9, 0.2, 0.2],
        [0.9, 0.9, 0.9],
    ])
    assert np.array_equal(stop_stage(scores, 0.3), [0, 1, 2])
    assert np.array_equal(stop_stage(scores, 0.95), [0, 0, 0])


def test_tau_calibration_escalates_until_the_miss_bound_holds():
    pattern_scores = np.array([[0.9, 0.1, 0.1], [0.9, 0.9, 0.1], [0.1, 0.1, 0.1]])
    pattern_alarm = np.array([[False, True, True], [False, False, True], [False, False, False]])
    pattern_y = np.array([True, True, False])
    scores = np.tile(pattern_scores, (40, 1))
    alarm = np.tile(pattern_alarm, (40, 1))
    y = np.tile(pattern_y, 40)
    selected = calibrate_tau(scores, alarm, y, beta=0.10, tau_grid=[0.95, 0.50, 0.05])
    assert selected["controlled"] is True
    assert selected["tau"] == 0.50
    stage = stop_stage(scores, selected["tau"])
    assert np.all(stage[0::3] == 1)
    assert np.all(stage[1::3] == 2)


def test_uncertainty_score_is_the_worse_of_the_two_doubts():
    score = uncertainty_score(np.array([0.1, 0.8]), np.array([0.5, 0.95]))
    assert score[0] == pytest.approx(1.0)   # gray zone dominates a small abstain fraction
    assert score[1] == pytest.approx(0.8)   # abstention dominates a confident probability


def test_prepare_triage_inputs_enforces_stop_on_alarm_monotonicity():
    # Raw alarm flips True -> False -> False across stages for patient 0, which
    # would break monotonicity unless stop-on-alarm is enforced.
    abstain = np.full((30, 3), 0.8)
    prob = np.full((30, 3), 0.5)
    alarm = np.zeros((30, 3), dtype=bool)
    alarm[:, 0] = True
    alarm[:, 1] = False
    alarm[:, 2] = False
    y = np.ones(30, dtype=bool)
    scores, alarm_cum = prepare_triage_inputs(abstain, prob, alarm)
    assert np.all(scores[:, 0] == 0.0)
    assert np.all(alarm_cum)
    sel = calibrate_tau(scores, alarm_cum, y, beta=0.10, tau_grid=[0.95, 0.50, 0.05])
    assert sel["controlled"] is True
    assert sel["tau"] == 0.95
    assert np.all(stop_stage(scores, sel["tau"]) == 0)


def test_gap_is_undefined_when_the_full_lead_is_not_better():
    assert measurement_gap(0.90, 0.80) == pytest.approx(0.10)
    assert gap_closure(0.85, 0.80, 0.90) == pytest.approx(0.5)
    assert np.isnan(gap_closure(0.85, 0.90, 0.88))
    assert misses_per_100(0.75) == pytest.approx(25.0)


def test_net_benefit_matches_the_definition():
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.1])
    out = net_benefit(y, scores, threshold=0.5)
    # TP=1, FP=1, n=4, odds=1 -> 1/4 - 1/4 = 0
    assert out["net_benefit"] == pytest.approx(0.0)
    assert out["tp"] == 1 and out["fp"] == 1


def test_watch_response_scales_a_known_sine():
    fs = 500.0
    t = np.arange(0, 1.0, 1.0 / fs)
    x = np.sin(2 * np.pi * 10 * t)
    response = fit_response("synthetic", [5.0, 10.0, 20.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5],
                            st_clinical_mv=0.10, st_watch_mv=0.07)
    assert response.gain == pytest.approx(0.5)
    assert response.st_error_mv == pytest.approx(-0.03)
    y = apply_response(x, fs, response)
    assert np.max(np.abs(y)) == pytest.approx(0.5, abs=0.02)
    with pytest.raises(ValueError):
        fit_response("bad", [5.0, 10.0], [0.0, 1.0], [0.5, 0.5])
