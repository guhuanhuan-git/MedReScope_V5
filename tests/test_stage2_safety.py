"""Tests for Stage 2A safety & dissociation pipeline."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medrescope.models.generators import RidgeGenerator
from medrescope.morphology.features import expand_standard_12, measure_morphology
from medrescope.morphology.interpretation import interpret
from medrescope.train.stage2_safety import (
    assert_unlocked_dev_only,
    extract_real_peaks,
    fit_predict_ridge_chunked,
    interpretations_to_arrays,
    make_synthetic_dev_bundles,
    measure_with_cached_peaks,
    select_primary_lambda,
)


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_lock_guard_refuses_fold10_and_locked_paths(analytic_cfg, tmp_path):
    with pytest.raises(PermissionError, match="locked"):
        assert_unlocked_dev_only([1, 10], [], analytic_cfg)
    with pytest.raises(PermissionError, match="locked"):
        assert_unlocked_dev_only([8], [tmp_path / "locked" / "out"], analytic_cfg)


def test_chunked_ridge_matches_sklearn_ridge(analytic_cfg):
    bundles = make_synthetic_dev_bundles(analytic_cfg, n_tr=12, n_8=6, n_9=6)
    tr, f8, f9 = bundles["train"], bundles["fold8"], bundles["fold9"]
    res = fit_predict_ridge_chunked(tr.x, f8.x, f9.x, alphas=(10.0,), radius=5, chunk_records=4)
    ref = RidgeGenerator(alpha=10.0, radius=5).fit(tr.x[:, 0, :], tr.x[:, 1:, :])
    p9_ref = ref.predict(f9.x[:, 0, :]).astype(np.float16).astype(np.float32)
    np.testing.assert_allclose(res["pred_fold9"].astype(np.float32), p9_ref, atol=2e-3, rtol=1e-2)


def test_cached_peaks_measure_matches_canonical_measure_morphology(analytic_cfg):
    bundles = make_synthetic_dev_bundles(analytic_cfg, n_tr=6, n_8=6, n_9=6)
    f9 = bundles["fold9"]
    x12, names12 = expand_standard_12(f9.x.astype(np.float64), f9.channel_names)
    ref_m = measure_morphology(x12, 100.0, names12, analytic_cfg)
    pks = extract_real_peaks(x12, 100.0, names12, analytic_cfg)
    fast_m = measure_with_cached_peaks(x12, 100.0, names12, analytic_cfg, pks)
    np.testing.assert_allclose(fast_m.st60, ref_m.st60, equal_nan=True)
    np.testing.assert_allclose(fast_m.qrs_amp, ref_m.qrs_amp, equal_nan=True)
    np.testing.assert_array_equal(fast_m.t_polarity, ref_m.t_polarity)


def test_select_primary_lambda_rule_and_fallback():
    df_qual = pd.DataFrame([
        {"arch": "unet", "objective": "l1", "lam": 0.0, "mi_sens_aligned_mean": 0.30, "mi_sens_aligned_sd": 0.02, "physok_mean": 80.0},
        {"arch": "unet", "objective": "l1", "lam": 0.03, "mi_sens_aligned_mean": 0.35, "mi_sens_aligned_sd": 0.02, "physok_mean": 75.0},
        {"arch": "unet", "objective": "l1", "lam": 0.12, "mi_sens_aligned_mean": 0.42, "mi_sens_aligned_sd": 0.02, "physok_mean": 78.0},
    ])
    sel = select_primary_lambda(df_qual)
    assert sel["fallback"] is False
    assert sel["selected_lambda"] == pytest.approx(0.12)

    df_null = pd.DataFrame([
        {"arch": "unet", "objective": "l1", "lam": 0.0, "mi_sens_aligned_mean": 0.30, "mi_sens_aligned_sd": 0.05, "physok_mean": 80.0},
        {"arch": "unet", "objective": "l1", "lam": 0.03, "mi_sens_aligned_mean": 0.31, "mi_sens_aligned_sd": 0.05, "physok_mean": 79.0},
    ])
    fb = select_primary_lambda(df_null)
    assert fb["fallback"] is True
    assert fb["selected_lambda"] == pytest.approx(0.12)


def test_stage2_safety_smoke_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path / "data"))
    train_dir = tmp_path / "stage2_out"
    drive_dir = tmp_path / "drive_copy"

    m_tr = _load_script("04b_stage2_safety.py")
    rc = m_tr.main(["--smoke", "--out-dir", str(train_dir), "--copy-to", str(drive_dir)])
    assert rc == 0

    m_ev = _load_script("04c_eval_stage2_safety.py")
    rc2 = m_ev.main(["--smoke", "--train-dir", str(train_dir), "--out-dir", str(train_dir), "--copy-to", str(drive_dir)])
    assert rc2 == 0

    expected = [
        "roundtrip_100_to_500_control.csv",
        "physiology_fold9_by_unit.csv",
        "physiology_fold9_summary.csv",
        "physiology_paired_stats.csv",
        "continuous_st_curve.csv",
        "statements_fold9_by_unit.csv",
        "statements_fold9_summary.csv",
        "dose_response_tests.csv",
        "lambda_selection.json",
        "evaluators_fold9.csv",
        "four_state_fold9.csv",
        "regression_to_mean_fold9.csv",
        "mechanism_imprint_fold9.csv",
    ]
    for fn in expected:
        assert (train_dir / fn).is_file(), f"missing {fn}"
        assert (drive_dir / fn).is_file(), f"missing synced {fn}"

    ev_df = pd.read_csv(train_dir / "evaluators_fold9.csv")
    da_rows = ev_df[ev_df["evaluator"] == "DA_resnet_fold8b"]
    assert not da_rows.empty
    assert set(da_rows["threshold_frozen_on"]) == {"fold8b"}

    mech_df = pd.read_csv(train_dir / "mechanism_imprint_fold9.csv")
    assert set(mech_df["arch"]) == {"unet", "resnet"}
    # Each architecture computes its own probability gain independently (C4/M5 check).
    gains = mech_df["mean_prob_gain_aux_minus_l1"].tolist()
    assert len(gains) == 2 and all(np.isfinite(gains))
