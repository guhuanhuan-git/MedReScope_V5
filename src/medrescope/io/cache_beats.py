"""Cache 500 Hz median beats for the statement ruler.

Development caches must not be written from ``data/locked``. The test-set run
is a separate script and is not this one.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd

from ..morphology.features import expand_standard_12, measure_morphology
from ..preprocess.signal import highpass, is_pacemaker, notch, qc_record, resample_to
from .readers import read_wfdb_mv


def _locked(path: Path) -> bool:
    return "locked" in {part.lower() for part in path.parts}


def cache_beats(records, lead_names: list[str], cfg, out_dir: Path) -> Path:
    """Measure each record at the statement sampling rate and store the beats.

    ``records`` yields ``(record_id, signal, fs)``. ``signal`` is (leads, time)
    in mV, in ``lead_names`` order. Records that fail QC are counted and not
    measured. Raw waveforms are not retained.
    """
    out_dir = Path(out_dir)
    if _locked(out_dir):
        raise PermissionError(f"refusing to write a development cache under {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    target_fs = float(cfg.get("sampling.statement_hz"))
    names = list(lead_names)
    beats = []
    kept_ids = []
    reasons = []
    twelve_names = None
    for rid, sig, rate in records:
        if not isinstance(rate, (int, float)):
            reasons.append({"record_id": rid, "passed": False, "reasons": str(rate)})
            continue
        qc = qc_record(sig, rate, cfg)
        if not qc["passed"]:
            reasons.append({"record_id": rid, "passed": False, "reasons": ",".join(qc["reasons"])})
            continue
        x = np.asarray(sig, dtype=float)
        if cfg.get("preprocess.highpass.zero_phase"):
            x = highpass(x, rate, cfg.get("preprocess.highpass.cutoff_hz"),
                         cfg.get("preprocess.highpass.order"))
        if cfg.get("preprocess.notch.enable"):
            x = notch(x, rate, cfg.get("preprocess.notch.freq_hz"), cfg.get("preprocess.notch.q"))
        x = resample_to(x, rate, target_fs)
        twelve, twelve_names = expand_standard_12(x[None, ...], names)
        measured = measure_morphology(twelve, target_fs, twelve_names, cfg)
        if not bool(measured.beat_valid[0]):
            reasons.append({"record_id": rid, "passed": False, "reasons": "no_beat"})
            continue
        beats.append(measured.median_beats[0])
        kept_ids.append(rid)
        reasons.append({"record_id": rid, "passed": True, "reasons": ""})
    if not beats:
        raise RuntimeError("every record failed QC or beat detection")
    np.savez_compressed(
        out_dir / "median_beats.npz",
        beats=np.stack(beats),
        record_ids=np.asarray(kept_ids),
        lead_names=np.asarray(twelve_names),
        fs=np.array([target_fs]),
    )
    flow = out_dir / "QC_FLOW.csv"
    header = "record_id,passed,reasons\n"
    body = "".join(f"{r['record_id']},{r['passed']},{r['reasons']}\n" for r in reasons)
    flow.write_text(header + body, encoding="utf-8")
    (out_dir / "cache_meta.json").write_text(json.dumps({
        "n_in": len(reasons),
        "n_kept": len(kept_ids),
        "fs": target_fs,
        "leads": twelve_names,
    }, indent=2), encoding="utf-8")
    return out_dir / "median_beats.npz"


@dataclass
class PtbxlRecordOutcome:
    ecg_id: int
    patient_id: int
    passed: bool
    primary_reason: str
    all_reasons: str
    age: float
    sex: int
    validated_by_human: bool
    y: np.ndarray
    beat_500hz: np.ndarray | None = None
    x_100hz: np.ndarray | None = None
    twelve_names: Tuple[str, ...] | None = None


def extract_superclass_matrix(
    df: pd.DataFrame, scp_path: str | Path, superclasses: Sequence[str]
) -> np.ndarray:
    """Map PTB-XL ``scp_codes`` to a binary ``(N, C)`` superclass matrix."""
    scp = pd.read_csv(scp_path, index_col=0)
    diag = pd.to_numeric(scp["diagnostic"], errors="coerce") == 1
    scp = scp.loc[diag].copy()
    sc_index = {str(name): idx for idx, name in enumerate(superclasses)}
    code_to_col: Dict[str, int] = {}
    for code, row in scp.iterrows():
        cls = row.get("diagnostic_class")
        if pd.notna(cls) and str(cls) in sc_index:
            code_to_col[str(code)] = sc_index[str(cls)]

    out = np.zeros((len(df), len(superclasses)), dtype=np.int8)
    for i, raw in enumerate(df["scp_codes"]):
        if isinstance(raw, dict):
            parsed = raw
        elif isinstance(raw, str) and raw.strip():
            parsed = ast.literal_eval(raw)
        else:
            parsed = {}
        for code in parsed.keys():
            col = code_to_col.get(str(code))
            if col is not None:
                out[i, col] = 1
    return out


def atomic_copy(src: str | Path, dst: str | Path) -> None:
    """Atomically copy a file (write `.tmp`, replace, and os.sync if available)."""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.parent / f".{dst_p.name}.tmp"
    shutil.copy2(src_p, tmp_p)
    os.replace(tmp_p, dst_p)
    if hasattr(os, "sync"):
        os.sync()


def _parse_sex_code(val: object, cfg) -> int:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return -1
    male = set(cfg.get("interpretation.sex_codes.male"))
    female = set(cfg.get("interpretation.sex_codes.female"))
    if val in male:
        return 0
    if val in female:
        return 1
    try:
        ival = int(val)
    except Exception:
        return -1
    if ival in male:
        return 0
    if ival in female:
        return 1
    return -1


def process_ptbxl_record(
    ecg_id: int,
    patient_id: int,
    filename_hr: str,
    age: object,
    sex: object,
    pacemaker: object,
    validated_by_human: object,
    y_row: np.ndarray,
    ptbxl_root: str | Path,
    cfg,
) -> PtbxlRecordOutcome:
    """Read, QC, filter, measure 500 Hz median beat and 100 Hz waveform for one record."""
    leads8 = list(cfg.get("leads.independent"))
    age_f = float(age) if age is not None and not (isinstance(age, float) and np.isnan(age)) else float("nan")
    sex_i = _parse_sex_code(sex, cfg)
    val_b = bool(validated_by_human) if validated_by_human is not None else False
    y_arr = np.asarray(y_row, dtype=np.int8)

    try:
        sig, fs, names, _ = read_wfdb_mv(Path(ptbxl_root) / filename_hr)
    except Exception as exc:  # noqa: BLE001
        return PtbxlRecordOutcome(
            ecg_id=int(ecg_id), patient_id=int(patient_id), passed=False,
            primary_reason="read_error", all_reasons=f"read_error:{exc}",
            age=age_f, sex=sex_i, validated_by_human=val_b, y=y_arr,
        )

    missing = [l for l in leads8 if l not in names]
    if missing:
        msg = "missing_leads:" + ";".join(missing)
        return PtbxlRecordOutcome(
            ecg_id=int(ecg_id), patient_id=int(patient_id), passed=False,
            primary_reason="missing_leads", all_reasons=msg,
            age=age_f, sex=sex_i, validated_by_human=val_b, y=y_arr,
        )

    idx = [names.index(l) for l in leads8]
    x8 = np.asarray(sig[idx], dtype=float)
    qc = qc_record(x8, float(fs), cfg, meta={"pacemaker": is_pacemaker(pacemaker)})
    if not qc["passed"]:
        reasons = [str(r) for r in qc["reasons"]]
        return PtbxlRecordOutcome(
            ecg_id=int(ecg_id), patient_id=int(patient_id), passed=False,
            primary_reason=reasons[0], all_reasons=";".join(reasons),
            age=age_f, sex=sex_i, validated_by_human=val_b, y=y_arr,
        )

    x = x8
    if cfg.get("preprocess.highpass.zero_phase"):
        x = highpass(x, float(fs), cfg.get("preprocess.highpass.cutoff_hz"),
                     cfg.get("preprocess.highpass.order"))
    if cfg.get("preprocess.notch.enable"):
        x = notch(x, float(fs), cfg.get("preprocess.notch.freq_hz"),
                  cfg.get("preprocess.notch.q"))
    if not np.isfinite(x).all():
        return PtbxlRecordOutcome(
            ecg_id=int(ecg_id), patient_id=int(patient_id), passed=False,
            primary_reason="nonfinite_filtered", all_reasons="nonfinite_filtered",
            age=age_f, sex=sex_i, validated_by_human=val_b, y=y_arr,
        )

    stmt_fs = float(cfg.get("sampling.statement_hz"))
    x_stmt = resample_to(x, float(fs), stmt_fs) if abs(float(fs) - stmt_fs) > 1e-9 else x
    twelve, twelve_names = expand_standard_12(x_stmt[None, ...], leads8)
    measured = measure_morphology(twelve, stmt_fs, twelve_names, cfg)
    if not bool(measured.beat_valid[0]):
        return PtbxlRecordOutcome(
            ecg_id=int(ecg_id), patient_id=int(patient_id), passed=False,
            primary_reason="no_beat", all_reasons="no_beat",
            age=age_f, sex=sex_i, validated_by_human=val_b, y=y_arr,
        )

    beat_500 = np.asarray(measured.median_beats[0], dtype=np.float32)
    if not np.isfinite(beat_500).all():
        return PtbxlRecordOutcome(
            ecg_id=int(ecg_id), patient_id=int(patient_id), passed=False,
            primary_reason="nonfinite_beat", all_reasons="nonfinite_beat",
            age=age_f, sex=sex_i, validated_by_human=val_b, y=y_arr,
        )

    analysis_fs = float(cfg.get("sampling.analysis_hz"))
    x_100 = np.asarray(resample_to(x, float(fs), analysis_fs), dtype=np.float32)
    expected_len = int(round(analysis_fs * float(cfg.get("sampling.duration_s"))))
    if x_100.shape != (len(leads8), expected_len) or not np.isfinite(x_100).all():
        return PtbxlRecordOutcome(
            ecg_id=int(ecg_id), patient_id=int(patient_id), passed=False,
            primary_reason="bad_100hz_shape", all_reasons=f"shape={x_100.shape}",
            age=age_f, sex=sex_i, validated_by_human=val_b, y=y_arr,
        )

    return PtbxlRecordOutcome(
        ecg_id=int(ecg_id), patient_id=int(patient_id), passed=True,
        primary_reason="", all_reasons="",
        age=age_f, sex=sex_i, validated_by_human=val_b, y=y_arr,
        beat_500hz=beat_500, x_100hz=x_100, twelve_names=tuple(twelve_names),
    )


def _worker_ptbxl_task(payload: tuple) -> PtbxlRecordOutcome:
    """Top-level picklable worker entry for ProcessPoolExecutor."""
    (ecg_id, patient_id, filename_hr, age, sex, pacemaker, validated_by_human,
     y_row, ptbxl_root, cfg) = payload
    return process_ptbxl_record(
        ecg_id=ecg_id,
        patient_id=patient_id,
        filename_hr=filename_hr,
        age=age,
        sex=sex,
        pacemaker=pacemaker,
        validated_by_human=validated_by_human,
        y_row=y_row,
        ptbxl_root=ptbxl_root,
        cfg=cfg,
    )
