from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medrescope.config import Config
from medrescope.morphology.calibrate import cohen_kappa_and_rates
from medrescope.morphology.features import expand_standard_12
from medrescope.morphology.mdd import half_split_with_statements
from synth import synth_leads


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_cohen_kappa_and_rates_known_table():
    a = np.array([True, True, True, True, False, False, False, False, True, False])
    b = np.array([True, True, True, False, False, False, False, False, False, False])
    st = cohen_kappa_and_rates(a, b)
    assert st["n"] == 10
    assert st["tp"] == 3 and st["fp"] == 2 and st["fn"] == 0 and st["tn"] == 5
    assert st["agree_rate"] == pytest.approx(0.8)
    assert st["flip_rate"] == pytest.approx(0.2)
    assert st["sensitivity"] == pytest.approx(1.0)
    assert st["specificity"] == pytest.approx(5.0 / 7.0)
    assert st["cohen_kappa"] == pytest.approx(0.6, abs=1e-6)


def test_half_split_with_statements_synthetic_500hz(analytic_cfg):
    x8, meta = synth_leads(fs=500.0, st_mv=0.12, t_mv=0.3, noise_mv=0.005, seed=7)
    x12, leads12 = expand_standard_12(x8[None, ...], meta["lead_names"])
    hs = half_split_with_statements(
        x12[0], 500.0, list(leads12), age=60.0, sex=0, cfg=analytic_cfg, seed=11
    )
    assert hs.ok is True
    assert hs.interp_a is not None and hs.interp_b is not None
    assert hs.interp_a.statements["st_elevation"].present is hs.interp_b.statements["st_elevation"].present


def test_end_to_end_calibrate_ruler_synthetic(tmp_path, monkeypatch):
    wfdb = pytest.importorskip("wfdb")
    ptb = tmp_path / "raw" / "ptbxl"
    plus = tmp_path / "raw" / "ptbxl_plus"
    rec_dir = ptb / "records500" / "00000"
    rec_dir.mkdir(parents=True)
    (plus / "features").mkdir(parents=True)
    (plus / "labels").mkdir(parents=True)

    leads = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    rows_meta = []
    f12_rows = []
    unig_rows = []
    st12_rows = []
    for idx in range(4):
        ecg_id = idx + 1
        rec_name = f"{ecg_id:05d}_hr"
        sig, _ = synth_leads(fs=500.0, st_mv=0.04 * (idx - 1), t_mv=0.25, noise_mv=0.004, seed=20 + idx)
        wfdb.wrsamp(
            record_name=rec_name, fs=500, units=["mV"] * len(leads),
            sig_name=leads, p_signal=sig.T, fmt=["16"] * len(leads),
            write_dir=str(rec_dir),
        )
        rows_meta.append({
            "ecg_id": ecg_id,
            "patient_id": 100 + idx,
            "strat_fold": 8,
            "filename_hr": f"records500/00000/{rec_name}",
            "age": 62.0,
            "sex": idx % 2,
            "pacemaker": float("nan"),
            "validated_by_human": True,
        })
        f12_rows.append({
            "ecg_id": ecg_id,
            "QRS_Dur_Global": 90.0 if idx < 3 else 135.0,
            "ST_Amp_I": 0.01 * idx,
            "ST_Amp_V2": 0.04 * (idx - 1),
            "T_Amp_V2": 0.25,
            "R_Amp_V3": 0.20 if idx == 0 else 0.80,
            "R_Amp_V5": 1.2,
            "R_Amp_V6": 1.1,
            "S_Amp_V1": -0.8,
            "QRS_AmpPP_I": 1.0,
            "Q_Dur_I": 0.0,
            "Q_Amp_I": 0.0,
        })
        unig_rows.append({
            "ecg_id": ecg_id,
            "QRS_Dur_I": 90.0,
            "QRS_Dur_II": 92.0,
            "ST_Amp80ms_V2": 0.04 * (idx - 1),
            "T_Amp_V2": 0.25,
            "R_Amp_V5": 1.2,
            "S_Amp_V1": -0.8,
            "Q_Dur_I": 0.0,
        })
        st12_rows.append({
            "ecg_id": ecg_id,
            "statements": "['STEMI']" if idx == 3 else "['NSR', 'NML']",
        })

    # Add a duplicate patient record in Fold 8 (must be dropped by patient_level)
    rows_meta.append({
        "ecg_id": 99, "patient_id": 100, "strat_fold": 8,
        "filename_hr": "records500/00000/00001_hr", "age": 62.0, "sex": 0,
        "pacemaker": float("nan"), "validated_by_human": True,
    })
    # Add a Fold 10 row that must be ignored completely
    rows_meta.append({
        "ecg_id": 100, "patient_id": 999, "strat_fold": 10,
        "filename_hr": "records500/00000/99999_hr", "age": 62.0, "sex": 0,
        "pacemaker": float("nan"), "validated_by_human": True,
    })

    pd.DataFrame(rows_meta).to_csv(ptb / "ptbxl_database.csv", index=False)
    pd.DataFrame(f12_rows).to_csv(plus / "features" / "12sl_features.csv", index=False)
    pd.DataFrame(unig_rows).to_csv(plus / "features" / "unig_features.csv", index=False)
    pd.DataFrame(st12_rows).to_csv(plus / "labels" / "12sl_statements.csv", index=False)

    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path))
    cal_mod = _load_script("03_calibrate_ruler.py")
    cfg = Config.load()
    out_dir = tmp_path / "ruler_out"
    copy_dir = tmp_path / "ruler_drive"
    rc = cal_mod.run_calibration(cfg, out_dir=out_dir, copy_to=copy_dir, workers=1)
    assert rc == 0

    expected = [
        "fold8_500hz_records.csv",
        "fold8_500hz_mdd_summary.csv",
        "fold8_7stmt_halfsplit.csv",
        "fold8_ptbxl_plus_bland_altman.csv",
        "12sl_statement_mapping.json",
        "fold8_12sl_kappa.csv",
        "RULER_CALIBRATION_REPORT.md",
    ]
    for name in expected:
        assert (out_dir / name).is_file()
        assert (copy_dir / name).is_file()

    recs = pd.read_csv(out_dir / "fold8_500hz_records.csv")
    assert len(recs) == 4  # patient-deduplicated Fold 8 only
    assert 99 not in recs["ecg_id"].values and 100 not in recs["ecg_id"].values
    ba = pd.read_csv(out_dir / "fold8_ptbxl_plus_bland_altman.csv")
    assert "12sl" in set(ba["source"]) and "unig" in set(ba["source"])
    assert np.isfinite(ba.loc[ba["ref_column"] == "QRS_Dur_Global", "bias_ruler_minus_ref"].iloc[0])
    kdf = pd.read_csv(out_dir / "fold8_12sl_kappa.csv")
    assert "poor_r_vs_12sl_rv3_0p3" in set(kdf["comparison"])
