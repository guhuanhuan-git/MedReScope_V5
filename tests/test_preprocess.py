from __future__ import annotations

import numpy as np
import pytest

from medrescope.preprocess.signal import (
    is_pacemaker,
    preprocess_record,
    qc_record,
    resample_to,
    to_millivolt,
)


def test_unit_conversion_is_verified():
    x = np.ones((2, 10))
    out, src = to_millivolt(x, "uV")
    assert out.max() == pytest.approx(0.001)
    assert src == "uV->mV"
    with pytest.raises(ValueError, match="unsupported signal unit"):
        to_millivolt(x, "ADU")


def test_resample_500_to_100_preserves_amplitude():
    fs_in, fs_out = 500.0, 100.0
    t = np.arange(int(fs_in * 10)) / fs_in
    x = np.sin(2 * np.pi * 5.0 * t)[None, :]
    y = resample_to(x, fs_in, fs_out)
    assert y.shape == (1, 1000)
    assert np.max(np.abs(y)) == pytest.approx(1.0, abs=0.02)


def test_resample_anti_aliased_no_boxcar():
    """A 30 Hz component must be attenuated by resample_poly to 100 Hz, not folded."""
    fs_in, fs_out = 500.0, 100.0
    t = np.arange(int(fs_in * 10)) / fs_in
    x = np.sin(2 * np.pi * 70.0 * t)[None, :]
    y = resample_to(x, fs_in, fs_out)
    # ignore the filter start-up transient at the very edges
    assert np.max(np.abs(y[:, 100:-100])) < 0.02


def test_both_cohorts_share_the_pipeline(analytic_cfg):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, (8, 5000))
    a = preprocess_record(x, 500.0, analytic_cfg)
    b = preprocess_record(x, 500.0, analytic_cfg)
    assert a.shape == (8, 1000)
    assert np.array_equal(a, b)


def test_qc_flags_flat_lead(analytic_cfg):
    x = np.random.default_rng(3).normal(0, 0.5, (8, 1000))
    x[6] = 0.0
    x[7] = 0.01
    qc = qc_record(x, 100.0, analytic_cfg)
    assert not qc["passed"]
    assert "flat_lead" in qc["reasons"]
    assert set(qc["flat_leads"]) == {6, 7}


def test_qc_flags_nan_and_clip(analytic_cfg):
    x = np.random.default_rng(1).normal(0, 0.5, (8, 1000))
    x[0, 5] = np.nan
    qc = qc_record(x, 100.0, analytic_cfg)
    assert "nan" in qc["reasons"]

    y = np.random.default_rng(2).normal(0, 0.5, (8, 1000))
    y[1, 100:140] = 3.0
    qc2 = qc_record(y, 100.0, analytic_cfg)
    assert "clip" in qc2["reasons"]


def test_preprocess_rejects_nan_instead_of_imputing(analytic_cfg):
    x = np.zeros((8, 500))
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="never impute"):
        preprocess_record(x, 500.0, analytic_cfg)


@pytest.mark.parametrize(
    "value,expected",
    [
        (float("nan"), False),
        (None, False),
        ("", False),
        ("nan", False),
        ("ja, pacemaker", True),
        ("ja, nan", True),
        (True, True),
        (False, False),
    ],
)
def test_is_pacemaker_handles_ptbxl_values(value, expected, analytic_cfg):
    assert is_pacemaker(value) is expected
    x = np.random.default_rng(4).normal(0, 0.5, (8, 1000))
    qc = qc_record(x, 100.0, analytic_cfg, meta={"pacemaker": value})
    assert ("pacemaker" in qc["reasons"]) is expected
    assert qc["passed"] is (not expected)


def test_qc_does_not_flag_quantized_isoelectric_baseline_as_clip(analytic_cfg):
    t = np.arange(5000) / 500.0
    x = np.zeros((8, 5000), dtype=float)
    for beat_t in np.arange(0.5, 9.5, 0.9):
        x += 1.5 * np.exp(-0.5 * ((t - beat_t) / 0.012) ** 2)[None, :]
        x -= 0.5 * np.exp(-0.5 * ((t - (beat_t + 0.02)) / 0.01) ** 2)[None, :]
    # 120-sample flat 0.000 mV isoelectric baseline between beats
    x[:, 1000:1120] = 0.0
    qc = qc_record(x, 500.0, analytic_cfg)
    assert "clip" not in qc["reasons"]
    assert qc["passed"] is True
