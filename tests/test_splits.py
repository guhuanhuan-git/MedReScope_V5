"""Splits: patient-level dedup, 8a/8b stratification, and the unlock guard."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from medrescope.splits import (
    make_splits,
    patient_level,
    require_unlocked,
    split_val_half,
)


def _meta(n_patients: int = 40, seed: int = 0) -> pd.DataFrame:
    rows = []
    ecg = 1
    for pid in range(1, n_patients + 1):
        fold = (pid % 10) + 1
        for k in range(2):  # two records per patient on some patients
            rows.append({"ecg_id": ecg, "patient_id": pid, "strat_fold": fold,
                         "filename_hr": f"records500/{pid:05d}/{ecg:05d}_hr",
                         "label_key": f"L{pid % 3}"})
            ecg += 1
    return pd.DataFrame(rows)


def test_patient_level_keeps_earliest_record():
    meta = _meta()
    out = patient_level(meta)
    assert out["patient_id"].is_unique
    for pid, grp in meta.groupby("patient_id"):
        assert out.loc[out.patient_id == pid, "ecg_id"].iloc[0] == grp.ecg_id.min()


def test_make_splits_are_disjoint_and_complete(analytic_cfg):
    meta = _meta()
    s = make_splits(meta, analytic_cfg)
    folds = analytic_cfg.get("splits.ptbxl")
    assert set(s.train.strat_fold) == set(folds["train_folds"])
    assert set(s.dev.strat_fold) == {folds["dev_fold"]}
    assert set(s.test.strat_fold) == {folds["test_fold"]}
    a = set(s.val_a.patient_id)
    b = set(s.val_b.patient_id)
    assert not (a & b), "8a and 8b share patients"
    assert a | b == set(s.val.patient_id)


def test_val_split_is_deterministic(analytic_cfg):
    meta = _meta()
    s1 = make_splits(meta, analytic_cfg)
    s2 = make_splits(meta, analytic_cfg)
    pd.testing.assert_frame_equal(s1.val_a, s2.val_a)
    pd.testing.assert_frame_equal(s1.val_b, s2.val_b)


def test_singleton_stratum_goes_to_threshold_half():
    val = pd.DataFrame({"ecg_id": [1, 2, 3], "patient_id": [1, 2, 3],
                        "label_key": ["solo", "big", "big"]})
    a, b = split_val_half(val, seed=1, fraction=0.5)
    assert 1 in set(b.patient_id), "singleton must not end up in the training half"


def test_unlock_guard_blocks_before_freeze(tmp_path):
    with pytest.raises(PermissionError):
        require_unlocked(tmp_path, "fold10")


def test_unlock_guard_requires_an_approver(tmp_path):
    marker = tmp_path / "analysis_plan" / "FROZEN.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"commit": "abc", "approved_by": ""}), encoding="utf-8")
    with pytest.raises(PermissionError):
        require_unlocked(tmp_path, "fold10")


def test_unlock_guard_returns_marker_after_freeze(tmp_path):
    marker = tmp_path / "analysis_plan" / "FROZEN.json"
    marker.parent.mkdir(parents=True)
    payload = {"commit": "abc123", "approved_by": "PI", "date": "2026-12-08"}
    marker.write_text(json.dumps(payload), encoding="utf-8")
    assert require_unlocked(tmp_path, "fold10")["commit"] == "abc123"
