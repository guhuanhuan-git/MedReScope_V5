"""Mechanism test: template imprinting must be able to fail, and to detect.

The V4 version could not fail (C4). These tests pin the two properties that make
the replacement falsifiable: a flat/absent implant produces a null result, and a
known implant is detected with high power.
"""

from __future__ import annotations

import numpy as np

from medrescope.mechanism import (
    class_templates,
    cosine,
    imprint_test,
    place_template,
    positive_control,
)

L, T, W = 7, 400, 80


def _template(rng, scale=1.0):
    """Structured beat shape with per-draw amplitudes, so classes are not collinear."""
    t = np.zeros((L, W))
    q_amp = scale * rng.uniform(0.10, 0.25)
    st_amp = scale * rng.uniform(-0.12, 0.12)
    t_amp = scale * rng.uniform(-0.15, 0.15)
    q_lo = int(rng.integers(25, 32))
    q_hi = q_lo + int(rng.integers(10, 18))
    t[:, q_lo:q_hi] = q_amp
    t[:, q_hi : q_hi + 12] = st_amp
    t[:, q_hi + 12 : q_hi + 30] = t_amp
    return t + rng.normal(0, 1e-4, size=(L, W))


def test_place_template_lands_on_the_peaks():
    rng = np.random.default_rng(0)
    tpl = _template(rng)
    peaks = [40, 140, 240]
    out = place_template(tpl, peaks, T, r_offset=30)
    assert out.shape == (L, T)
    assert np.allclose(out[:, 10:90], tpl)          # first beat
    assert np.allclose(out[:, 110:190], tpl)        # second beat
    assert np.allclose(out[:, 350:], 0.0)           # nothing past the last beat


def test_class_templates_are_differences_from_norm():
    rng = np.random.default_rng(1)
    norm = _template(rng, 1.0)
    path = norm + _template(rng, 0.5)
    tpl = class_templates({0: norm, 1: path}, norm_label=0)
    assert set(tpl) == {1}
    assert np.allclose(tpl[1], path - norm)


def test_null_delta_is_not_detected():
    rng = np.random.default_rng(2)
    tpls = {1: _template(rng), 2: _template(rng, 0.7)}
    n = 24
    labels = np.array([1, 2] * (n // 2))
    peaks = [[40, 140, 240, 340]] * n
    deltas = rng.normal(0, 0.02, size=(n, L, T))
    res = imprint_test(deltas, [None, tpls[1], tpls[2]], labels, peaks, r_offset=30,
                       n_permutations=300, seed=4)
    assert not res.detected(0.05)
    assert abs(res.observed) < 0.15


def test_known_implant_is_detected():
    rng = np.random.default_rng(3)
    tpls = {1: _template(rng), 2: _template(rng, 0.7)}
    n = 24
    labels = np.array([1, 2] * (n // 2))
    peaks = [[40, 140, 240, 340]] * n
    deltas = rng.normal(0, 0.01, size=(n, L, T))
    for i, c in enumerate(labels):
        pat = place_template(tpls[c], peaks[i], T, r_offset=30)
        deltas[i] = deltas[i] + 0.5 * pat
    res = imprint_test(deltas, [None, tpls[1], tpls[2]], labels, peaks, r_offset=30,
                       n_permutations=300, seed=5)
    assert res.detected(0.01)
    assert res.observed > res.null_q95


def test_template_of_the_wrong_class_is_not_detected():
    """Specificity: implanting class 2's pattern into class 1 must not pass."""
    rng = np.random.default_rng(9)
    tpls = {1: _template(rng), 2: _template(rng, 0.7)}
    n = 24
    labels = np.array([1, 2] * (n // 2))
    peaks = [[40, 140, 240, 340]] * n
    deltas = rng.normal(0, 0.01, size=(n, L, T))
    for i, c in enumerate(labels):
        wrong = 2 if c == 1 else 1
        deltas[i] = deltas[i] + 0.5 * place_template(tpls[wrong], peaks[i], T, r_offset=30)
    res = imprint_test(deltas, [None, tpls[1], tpls[2]], labels, peaks, r_offset=30,
                       n_permutations=300, seed=10)
    assert res.observed < res.null_q95


def test_positive_control_separates_absent_from_strong_implant():
    rng = np.random.default_rng(6)
    tpls = {1: _template(rng), 2: _template(rng, 0.7)}
    n = 16
    labels = np.array([1, 2] * (n // 2))
    peaks = [[40, 140, 240, 340]] * n
    deltas = rng.normal(0, 0.01, size=(n, L, T))
    power = positive_control(deltas, [None, tpls[1], tpls[2]], labels, peaks, r_offset=30,
                             amplitudes=(0.0, 0.5), n_permutations=200, n_sims=8, seed=7)
    assert power[0.0] <= 0.25
    assert power[0.5] >= 0.75


def test_cosine_is_scale_invariant():
    rng = np.random.default_rng(8)
    a = rng.normal(size=(L, T))
    assert abs(cosine(a, 5 * a) - 1.0) < 1e-9
    assert abs(cosine(a, -a) + 1.0) < 1e-9
    assert np.isnan(cosine(a, np.zeros_like(a)))
