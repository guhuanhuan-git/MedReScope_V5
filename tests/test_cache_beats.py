from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medrescope.config import Config
from medrescope.io.cache_beats import extract_superclass_matrix
from tests.synth import synth_leads


def _load_script(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_extract_superclass_matrix(tmp_path):
    scp = pd.DataFrame(
        {
            "diagnostic": [1.0, 1.0, 1.0, 0.0],
            "diagnostic_class": ["NORM", "MI", "STTC", "RHYTHM"],
        },
        index=["NORM", "IMI", "NDT", "SR"],
    )
    scp_path = tmp_path / "scp_statements.csv"
    scp.to_csv(scp_path)

    df = pd.DataFrame(
        {
            "scp_codes": [
                "{'NORM': 100.0, 'SR': 0.0}",
                "{'IMI': 80.0, 'NDT': 50.0}",
                "{'SR': 0.0}",
            ]
        }
    )
    mat = extract_superclass_matrix(df, scp_path, ["NORM", "MI", "STTC", "CD", "HYP"])
    assert mat.dtype == np.int8
    assert mat.tolist() == [
        [1, 0, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 0, 0, 0, 0],
    ]


def test_cache_beats_refuses_fold_10(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path))
    cache_mod = _load_script("05_cache_beats.py")
    cfg = Config.load()
    with pytest.raises(PermissionError, match="Fold 10"):
        cache_mod.run_cache(cfg, folds=[8, 10], out_dir=tmp_path / "interim")


def test_end_to_end_synthetic_ptbxl_fold_cache(tmp_path, monkeypatch):
    wfdb = pytest.importorskip("wfdb")
    ptb = tmp_path / "raw" / "ptbxl"
    rec_dir = ptb / "records500" / "00000"
    rec_dir.mkdir(parents=True)

    leads = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    for idx, name in enumerate(["00001_hr", "00002_hr", "00003_hr"]):
        sig, _ = synth_leads(fs=500.0, st_mv=0.05 * idx, seed=10 + idx)
        # wfdb.wrsamp takes (T, L) in physical mV
        wfdb.wrsamp(
            record_name=name,
            fs=500,
            units=["mV"] * len(leads),
            sig_name=leads,
            p_signal=sig.T,
            fmt=["16"] * len(leads),
            write_dir=str(rec_dir),
        )

    scp = pd.DataFrame(
        {"diagnostic": [1.0, 1.0], "diagnostic_class": ["NORM", "MI"]},
        index=["NORM", "IMI"],
    )
    scp.to_csv(ptb / "scp_statements.csv")

    meta = pd.DataFrame(
        {
            "ecg_id": [1, 2, 3],
            "patient_id": [101, 102, 103],
            "strat_fold": [8, 8, 8],
            "filename_hr": [
                "records500/00000/00001_hr",
                "records500/00000/00002_hr",
                "records500/00000/00003_hr",
            ],
            "age": [60.0, 72.0, 55.0],
            "sex": [0, 1, 0],
            "pacemaker": [float("nan"), "ja, pacemaker", None],
            "validated_by_human": [True, True, False],
            "scp_codes": ["{'NORM': 100.0}", "{'IMI': 100.0}", "{'IMI': 80.0}"],
        }
    )
    meta.to_csv(ptb / "ptbxl_database.csv", index=False)

    monkeypatch.setenv("MEDRESCOPE_DATA_ROOT", str(tmp_path))
    cache_mod = _load_script("05_cache_beats.py")
    train_mod = _load_script("04_train_units.py")
    cfg = Config.load()
    out_dir = tmp_path / "interim"
    copy_dir = tmp_path / "drive_interim"

    rc = cache_mod.run_cache(cfg, folds=[8], out_dir=out_dir, copy_to=copy_dir, workers=1)
    assert rc == 0

    for d in (out_dir, copy_dir):
        assert (d / "beats_500hz_fold8.npz").is_file()
        assert (d / "arrays_ptbxl_fold8.npz").is_file()
        assert (d / "QC_FLOW_fold8.csv").is_file()
        assert (d / "QC_FLOW.csv").is_file()
        assert (d / "QC_FLOW_summary.csv").is_file()

    qc = pd.read_csv(out_dir / "QC_FLOW_fold8.csv")
    assert len(qc) == 3
    kept = qc[qc["passed"]]
    excl = qc[~qc["passed"]]
    assert len(kept) + len(excl) == len(qc)
    assert list(kept["record_id"]) == [1, 3]
    assert list(excl["record_id"]) == [2]
    assert list(excl["primary_reason"]) == ["pacemaker"]

    beats = np.load(out_dir / "beats_500hz_fold8.npz", allow_pickle=False)
    assert beats["median_beats"].shape[0] == 2
    assert beats["median_beats"].shape[1] == 12
    assert beats["median_beats"].dtype == np.float32
    assert float(beats["fs"][0]) == 500.0
    assert json.loads(str(beats["lead_names"]))[0] == "I"

    arr = train_mod.load_fold(cfg, "ptbxl_fold8")
    assert arr.x.shape == (2, 8, 1000)
    assert arr.x.dtype == np.float32
    assert arr.y.shape == (2, 5)
    assert arr.y.dtype == np.int8
    assert arr.record_ids.tolist() == [1, 3]
    assert arr.y.tolist() == [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]]
