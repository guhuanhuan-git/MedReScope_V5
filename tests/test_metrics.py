from __future__ import annotations

import numpy as np
import pytest

from helpers import make_cfg
from medrescope.metrics.physiology import (
    four_state,
    four_state_table,
    physok,
    qrs_ratio,
    st_mae,
    t_concordance,
)
from medrescope.morphology.features import MorphologyResult

NAMES = ["II", "V1", "V2", "V3", "V4", "V5", "V6"]


def fake(shape, st60=None, t_pol=None, qrs=None):
    n, L = shape
    zeros = np.zeros((n, L), dtype=float)
    return MorphologyResult(
        lead_names=list(NAMES),
        fs=100.0,
        st_j=zeros.copy(),
        st60=zeros.copy() if st60 is None else np.asarray(st60, dtype=float),
        st40=zeros.copy(),
        t_amp=zeros.copy(),
        t_polarity=zeros.astype(int) if t_pol is None else np.asarray(t_pol, dtype=int),
        qrs_amp=zeros.copy() if qrs is None else np.asarray(qrs, dtype=float),
        r_amp=zeros.copy(),
        baseline=zeros.copy(),
        qrs_onset_ms=np.zeros(n),
        j_point_ms=np.zeros(n),
        qrs_duration_ms=np.zeros(n),
        n_beats=np.full(n, 8),
        beat_valid=np.ones(n, dtype=bool),
        delineation_ok=np.ones(n, dtype=bool),
    )


def test_st_mae_ignores_nan_leads():
    real = fake((1, 7), st60=np.zeros((1, 7)))
    gen = fake((1, 7), st60=np.array([[0.1, np.nan, 0.1, 0.1, 0.1, 0.1, 0.1]]))
    assert st_mae(real, gen)[0] == pytest.approx(0.1)


def test_qrs_ratio_is_median_and_rejects_near_zero_denominator():
    real = fake((1, 7), qrs=np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.001]]))
    gen = fake((1, 7), qrs=np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0]]))
    ratio = qrs_ratio(real, gen, leads=NAMES[1:])[0]
    assert ratio == pytest.approx(1.0)


def test_qrs_ratio_nan_when_all_denominators_fail():
    real = fake((1, 7), qrs=np.full((1, 7), 1e-4))
    gen = fake((1, 7), qrs=np.ones((1, 7)))
    assert np.isnan(qrs_ratio(real, gen, leads=NAMES[1:])[0])


def test_t_concordance_excludes_flat_leads():
    real = fake((1, 7), t_pol=np.array([[1, 1, 1, 0, 0, 1, 1]]))
    gen = fake((1, 7), t_pol=np.array([[-1, 1, 1, 0, 1, -1, 1]]))
    # comparable leads: II, V1, V2, V5, V6 (flat excluded on either side)
    assert t_concordance(real, gen, leads=NAMES)[0] == pytest.approx(3 / 5)


def test_physok_requires_all_components(analytic_cfg):
    real = fake((3, 7), st60=np.zeros((3, 7)), t_pol=np.ones((3, 7), dtype=int),
                qrs=np.ones((3, 7)))
    gen = fake((3, 7), st60=np.array([[0.01] * 7, [0.20] * 7, [0.01] * 7]),
               t_pol=np.array([[1] * 7, [1] * 7, [-1] * 7]), qrs=np.ones((3, 7)))
    res = physok(real, gen, analytic_cfg)
    assert res.ok.tolist() == [True, False, False]
    assert res.valid.all()


def test_physok_fails_loudly_when_thresholds_unset(base_cfg):
    unset_cfg = make_cfg(base_cfg, **{"physok.st_tolerance_mv": None})
    real = fake((1, 7), st60=np.zeros((1, 7)), t_pol=np.ones((1, 7), dtype=int),
                qrs=np.ones((1, 7)))
    with pytest.raises(ValueError, match="PhysOK band"):
        physok(real, real, unset_cfg)


def test_four_state_labels():
    diag = np.array([True, True, False, False])
    phys = np.array([True, False, True, False])
    assert four_state(diag, phys).tolist() == ["A", "B", "C", "D"]


def test_four_state_table_denominators():
    diag = np.array([True, True, False, True, False])
    phys = np.array([True, False, True, False, False])
    y = np.array([True, True, True, False, False])
    pred = np.array([True, True, False, True, False])
    tab = four_state_table(diag, phys, y, pred)
    assert tab["n"] == 5
    assert tab["n_diag_ok"] == 3
    assert tab["n_true_pos"] == 3
    assert tab["n_tp_detected"] == 2
    assert tab["counts"] == {"A": 1, "B": 2, "C": 1, "D": 1}
    assert tab["state_b"]["all"]["num"] == 2 and tab["state_b"]["all"]["den"] == 5
    assert tab["state_b"]["among_true_pos"]["num"] == 1
    assert tab["state_b"]["among_true_pos"]["den"] == 3
