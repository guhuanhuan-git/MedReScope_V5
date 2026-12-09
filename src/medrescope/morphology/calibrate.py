"""Fold 8 500 Hz 7-statement clinical ruler calibration against self-reproducibility and PTB-XL+."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from ..io.readers import read_wfdb_mv
from ..metrics.agreement import bland_altman
from ..preprocess.signal import highpass, is_pacemaker, notch, qc_record, resample_to
from .features import expand_standard_12, measure_morphology
from .interpretation import STATEMENTS, interpret
from .mdd import HalfSplitResult, half_split_with_statements

TWELVE_LEADS: Tuple[str, ...] = (
    "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"
)

STATEMENT_12SL_MAPPING: Dict[str, List[str]] = {
    "st_elevation": [
        "STEMI", "SERYR1", "SERYR2", "AINJ", "LINJ", "IINJ", "ALINJ", "ILINJ",
        "IIOHAI", "AIOHAI", "LIOHAI", "ALIHAI", "ILIHAI",
    ],
    "st_depression": [
        "STDEP2", "JST", "SSBINJ", "ASBINJ", "LSBINJ", "ISBINJ", "MSTDIL", "MSTDAS", "MSTDAL",
    ],
    "t_wave_inversion": [
        "NT", "NSTT", "QRST", "ILT", "AT", "MAT", "LT", "MLT", "IT", "MIT", "MILT", "ALT", "MALT",
    ],
    "pathological_q": ["SMI", "AMI", "LMI", "IMI", "IPMI", "POSTMI", "ASMI", "ALMI"],
    "wide_qrs": ["WQTACH", "$SWQR", "RBBB", "LBBB", "IVCB", "IVCD", "QRSW", "QRSW-2ST"],
    "left_ventricular_hypertrophy": [
        "SOKOLYON", "CORNPROD", "LVH", "LVH2", "LVH3", "QRSV", "BIVH",
    ],
    "left_ventricular_hypertrophy_sokolow_only": ["SOKOLYON"],
    "poor_r_wave_progression": [],
}


def cohen_kappa_and_rates(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, float]:
    """Binary agreement, flip rate, sensitivity/specificity (a vs ref b), and Cohen's kappa."""
    xa = np.asarray(a, dtype=bool)
    xb = np.asarray(b, dtype=bool)
    n = int(xa.size)
    if n == 0:
        nan = float("nan")
        return {
            "n": 0, "prev_a": nan, "prev_b": nan, "agree_rate": nan,
            "flip_rate": nan, "cohen_kappa": nan, "tp": 0, "fp": 0, "fn": 0, "tn": 0,
            "sensitivity": nan, "specificity": nan,
        }
    tp = int(np.sum(xa & xb))
    fp = int(np.sum(xa & ~xb))
    fn = int(np.sum(~xa & xb))
    tn = int(np.sum(~xa & ~xb))
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    denom = 1.0 - pe
    kappa = (po - pe) / denom if denom > 1e-12 else float("nan")
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return {
        "n": n,
        "prev_a": (tp + fp) / n,
        "prev_b": (tp + fn) / n,
        "agree_rate": po,
        "flip_rate": 1.0 - po,
        "cohen_kappa": float(kappa),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "sensitivity": float(sens),
        "specificity": float(spec),
    }


def _failed_half(reason: str, n_leads: int) -> HalfSplitResult:
    nan = np.full(n_leads, np.nan)
    return HalfSplitResult(False, reason, 0, nan, nan, nan, np.nan, np.nan)


def _record_nan_fields(row: dict) -> None:
    for lead in TWELVE_LEADS:
        for prefix in ("st_j", "st60", "t_amp", "r_amp", "s_depth", "qrs_amp", "q_dur", "q_depth"):
            row[f"{prefix}_{lead}"] = np.nan
    for stmt in STATEMENTS:
        row[f"full_{stmt}"] = np.nan
        row[f"half_a_{stmt}"] = np.nan
        row[f"half_b_{stmt}"] = np.nan


def _to_tri(val: bool | None) -> float:
    return np.nan if val is None else float(bool(val))


def calibrate_one_record(payload: tuple) -> Tuple[dict, HalfSplitResult]:
    """Process one patient-deduplicated 500 Hz record for Fold 8 ruler calibration."""
    ecg_id, patient_id, filename_hr, age, sex, pacemaker, validated_by_human, ptbxl_root, cfg, seed = payload
    leads8 = list(cfg.get("leads.independent"))
    stmt_fs = float(cfg.get("sampling.statement_hz"))

    row = {
        "ecg_id": int(ecg_id),
        "patient_id": int(patient_id),
        "age": float(age) if age is not None and not (isinstance(age, float) and np.isnan(age)) else np.nan,
        "sex": sex,
        "validated_by_human": bool(validated_by_human),
        "qc_passed": False,
        "qc_reasons": "",
        "full_beat_valid": False,
        "full_delineation_ok": False,
        "half_ok": False,
        "half_reason": "",
        "n_beats": 0,
        "qrs_dur_ms": np.nan,
    }
    _record_nan_fields(row)

    try:
        sig, fs, names, _ = read_wfdb_mv(Path(ptbxl_root) / filename_hr)
    except Exception as exc:  # noqa: BLE001
        row["qc_reasons"] = f"read_error:{exc}"
        return row, _failed_half("read_error", len(TWELVE_LEADS))

    missing = [l for l in leads8 if l not in names]
    if missing:
        row["qc_reasons"] = "missing_leads:" + ";".join(missing)
        return row, _failed_half("missing_leads", len(TWELVE_LEADS))

    x8 = np.asarray(sig[[names.index(l) for l in leads8]], dtype=float)
    qc = qc_record(x8, float(fs), cfg, meta={"pacemaker": is_pacemaker(pacemaker)})
    if not qc["passed"]:
        reasons = ";".join(str(r) for r in qc["reasons"])
        row["qc_reasons"] = reasons
        return row, _failed_half("qc:" + reasons, len(TWELVE_LEADS))

    row["qc_passed"] = True
    x = x8
    if cfg.get("preprocess.highpass.zero_phase"):
        x = highpass(x, float(fs), cfg.get("preprocess.highpass.cutoff_hz"),
                     cfg.get("preprocess.highpass.order"))
    if cfg.get("preprocess.notch.enable"):
        x = notch(x, float(fs), cfg.get("preprocess.notch.freq_hz"), cfg.get("preprocess.notch.q"))
    if not np.isfinite(x).all():
        row["qc_reasons"] = "nonfinite_filtered"
        row["qc_passed"] = False
        return row, _failed_half("nonfinite_filtered", len(TWELVE_LEADS))

    x_stmt = resample_to(x, float(fs), stmt_fs) if abs(float(fs) - stmt_fs) > 1e-9 else x
    twelve, twelve_names = expand_standard_12(x_stmt[None, ...], leads8)
    morph = measure_morphology(twelve, stmt_fs, twelve_names, cfg)
    row["full_beat_valid"] = bool(morph.beat_valid[0])
    row["full_delineation_ok"] = bool(morph.delineation_ok[0])
    row["n_beats"] = int(morph.n_beats[0])
    row["qrs_dur_ms"] = float(morph.qrs_duration_ms[0])

    lead_idx = {name: i for i, name in enumerate(twelve_names)}
    for lead in TWELVE_LEADS:
        li = lead_idx[lead]
        row[f"st_j_{lead}"] = float(morph.st_j[0, li])
        row[f"st60_{lead}"] = float(morph.st60[0, li])
        row[f"t_amp_{lead}"] = float(morph.t_amp[0, li])
        row[f"r_amp_{lead}"] = float(morph.r_amp[0, li])
        row[f"s_depth_{lead}"] = float(morph.s_depth_mv[0, li])
        row[f"qrs_amp_{lead}"] = float(morph.qrs_amp[0, li])
        row[f"q_dur_{lead}"] = float(morph.q_dur_ms[0, li])
        row[f"q_depth_{lead}"] = float(morph.q_depth_mv[0, li])

    full_interp = interpret(morph, age, sex, cfg)[0]
    for stmt in STATEMENTS:
        row[f"full_{stmt}"] = _to_tri(full_interp.statements[stmt].present)

    hs = half_split_with_statements(
        twelve[0], stmt_fs, list(twelve_names), age, sex, cfg, seed=int(seed) + int(ecg_id)
    )
    row["half_ok"] = bool(hs.ok)
    row["half_reason"] = hs.reason
    if hs.ok and hs.interp_a is not None and hs.interp_b is not None:
        for stmt in STATEMENTS:
            row[f"half_a_{stmt}"] = _to_tri(hs.interp_a.statements[stmt].present)
            row[f"half_b_{stmt}"] = _to_tri(hs.interp_b.statements[stmt].present)
    return row, hs.half_split


def summarise_statement_half_split(rec_df: pd.DataFrame) -> pd.DataFrame:
    """Compute half-split reproducibility and Cohen's kappa for each of the 7 statements."""
    rows = []
    half_ok = rec_df[rec_df["half_ok"]].copy()
    for stmt in STATEMENTS:
        fa = half_ok[f"half_a_{stmt}"]
        fb = half_ok[f"half_b_{stmt}"]
        ff = half_ok[f"full_{stmt}"]
        valid = fa.notna() & fb.notna()
        a = fa[valid].astype(bool).to_numpy()
        b = fb[valid].astype(bool).to_numpy()
        stats = cohen_kappa_and_rates(a, b)
        f_valid = ff[ff.notna()].astype(bool)
        prev_full = float(f_valid.mean()) if len(f_valid) > 0 else float("nan")
        rows.append({
            "statement": stmt,
            "n_valid": stats["n"],
            "prev_full": prev_full,
            "prev_half_a": stats["prev_a"],
            "prev_half_b": stats["prev_b"],
            "agree_rate": stats["agree_rate"],
            "flip_rate": stats["flip_rate"],
            "cohen_kappa": stats["cohen_kappa"],
            "tp_ab": stats["tp"],
            "fp_ab": stats["fp"],
            "fn_ab": stats["fn"],
            "tn_ab": stats["tn"],
        })
    return pd.DataFrame(rows)


def _pair_stats(true_vals: np.ndarray, pred_vals: np.ndarray) -> Dict[str, float]:
    t = np.asarray(true_vals, dtype=float).ravel()
    p = np.asarray(pred_vals, dtype=float).ravel()
    good = np.isfinite(t) & np.isfinite(p)
    t, p = t[good], p[good]
    if t.size < 3:
        nan = float("nan")
        mae = float(np.mean(np.abs(p - t))) if t.size > 0 else nan
        bias = float(np.mean(p - t)) if t.size > 0 else nan
        return {
            "slope": nan, "intercept": nan, "r2": nan, "bias": bias,
            "sd_diff": nan, "loa_low": nan, "loa_high": nan,
            "n": int(t.size), "pearson_r": nan, "mae": mae,
        }
    if np.std(t) < 1e-12:
        diff = p - t
        bias = float(np.mean(diff))
        sd = float(np.std(diff, ddof=1))
        nan = float("nan")
        return {
            "slope": nan, "intercept": nan, "r2": nan, "bias": bias,
            "sd_diff": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
            "n": int(t.size), "pearson_r": nan, "mae": float(np.mean(np.abs(diff))),
        }
    ba = bland_altman(t, p).as_dict()
    r = float(np.corrcoef(t, p)[0, 1]) if np.std(p) > 1e-12 else float("nan")
    mae = float(np.mean(np.abs(p - t)))
    ba["pearson_r"] = r
    ba["mae"] = mae
    return ba


def compute_ptbxl_plus_bland_altman(
    rec_df: pd.DataFrame, plus_dir: Path
) -> pd.DataFrame:
    """Compare our 500 Hz ruler against unit-verified PTB-XL+ 12SL and Uni-G features."""
    rows: List[dict] = []
    valid_rec = rec_df[rec_df["full_delineation_ok"]].copy()
    feat_dir = plus_dir / "features"

    def _add(source: str, feature: str, lead: str, ref_col: str, ref_vals, pred_vals):
        st = _pair_stats(ref_vals, pred_vals)
        rows.append({
            "source": source,
            "feature": feature,
            "lead": lead,
            "ref_column": ref_col,
            "n": st["n"],
            "bias_ruler_minus_ref": st["bias"],
            "sd_diff": st["sd_diff"],
            "loa_low": st["loa_low"],
            "loa_high": st["loa_high"],
            "mae": st["mae"],
            "pearson_r": st["pearson_r"],
            "slope": st["slope"],
            "r2": st["r2"],
        })

    f12_path = feat_dir / "12sl_features.csv"
    if f12_path.is_file() and not valid_rec.empty:
        m = valid_rec.merge(pd.read_csv(f12_path), on="ecg_id", how="inner", suffixes=("", "_12sl"))
        if "QRS_Dur_Global" in m.columns:
            _add("12sl", "qrs_duration_ms", "Global", "QRS_Dur_Global",
                 m["QRS_Dur_Global"].to_numpy(), m["qrs_dur_ms"].to_numpy())
        specs_12sl = [
            ("st_j_mv", "st_j", "ST_Amp", 1.0),
            ("t_amp_mv", "t_amp", "T_Amp", 1.0),
            ("r_amp_mv", "r_amp", "R_Amp", 1.0),
            ("s_depth_mv", "s_depth", "S_Amp", -1.0),
            ("qrs_amp_mv", "qrs_amp", "QRS_AmpPP", 1.0),
            ("q_dur_ms", "q_dur", "Q_Dur", 1.0),
            ("q_depth_mv", "q_depth", "Q_Amp", -1.0),
        ]
        for feat_name, our_pfx, ref_pfx, sign in specs_12sl:
            pool_ref, pool_our = [], []
            for lead in TWELVE_LEADS:
                rc, oc = f"{ref_pfx}_{lead}", f"{our_pfx}_{lead}"
                if rc in m.columns and oc in m.columns:
                    rv = sign * m[rc].to_numpy(dtype=float)
                    ov = m[oc].to_numpy(dtype=float)
                    _add("12sl", feat_name, lead, rc, rv, ov)
                    pool_ref.append(rv)
                    pool_our.append(ov)
            if pool_ref:
                _add("12sl", feat_name, "POOLED_12", f"{ref_pfx}_*",
                     np.concatenate(pool_ref), np.concatenate(pool_our))

    unig_path = feat_dir / "unig_features.csv"
    if unig_path.is_file() and not valid_rec.empty:
        m = valid_rec.merge(pd.read_csv(unig_path), on="ecg_id", how="inner", suffixes=("", "_unig"))
        qrs_cols = [f"QRS_Dur_{l}" for l in TWELVE_LEADS if f"QRS_Dur_{l}" in m.columns]
        if qrs_cols:
            ref_qrs = np.nanmedian(m[qrs_cols].to_numpy(dtype=float), axis=1)
            _add("unig", "qrs_duration_ms", "Global_med", "median(QRS_Dur_*)",
                 ref_qrs, m["qrs_dur_ms"].to_numpy(dtype=float))
        specs_unig = [
            ("st60_vs_st80_mv", "st60", "ST_Amp80ms", 1.0),
            ("t_amp_mv", "t_amp", "T_Amp", 1.0),
            ("r_amp_mv", "r_amp", "R_Amp", 1.0),
            ("s_depth_mv", "s_depth", "S_Amp", -1.0),
            ("q_dur_ms", "q_dur", "Q_Dur", 1.0),
        ]
        for feat_name, our_pfx, ref_pfx, sign in specs_unig:
            pool_ref, pool_our = [], []
            for lead in TWELVE_LEADS:
                rc, oc = f"{ref_pfx}_{lead}", f"{our_pfx}_{lead}"
                if rc in m.columns and oc in m.columns:
                    rv = sign * m[rc].to_numpy(dtype=float)
                    ov = m[oc].to_numpy(dtype=float)
                    _add("unig", feat_name, lead, rc, rv, ov)
                    pool_ref.append(rv)
                    pool_our.append(ov)
            if pool_ref:
                _add("unig", feat_name, "POOLED_12", f"{ref_pfx}_*",
                     np.concatenate(pool_ref), np.concatenate(pool_our))

    return pd.DataFrame(rows)


def _parse_12sl_set(val: object) -> set[str]:
    if not isinstance(val, str) or not val.strip():
        return set()
    try:
        parsed = ast.literal_eval(val)
    except Exception:
        return set()
    return {str(item) for item in parsed}


def compute_12sl_kappa(
    rec_df: pd.DataFrame, plus_dir: Path
) -> Tuple[pd.DataFrame, Mapping[str, List[str]]]:
    """Compare full-record Fold 8 7-statement calls against 12SL acronyms and features."""
    rows: List[dict] = []
    valid_rec = rec_df[rec_df["full_delineation_ok"]].copy()

    st_path = plus_dir / "labels" / "12sl_statements.csv"
    if st_path.is_file() and not valid_rec.empty:
        st12 = pd.read_csv(st_path, usecols=["ecg_id", "statements"])
        m = valid_rec.merge(st12, on="ecg_id", how="inner")
        m["_codes"] = [_parse_12sl_set(v) for v in m["statements"]]
        for comp_name, codes in STATEMENT_12SL_MAPPING.items():
            stmt = "left_ventricular_hypertrophy" if comp_name == "left_ventricular_hypertrophy_sokolow_only" else comp_name
            col = f"full_{stmt}"
            if not codes:
                rows.append({
                    "comparison": comp_name, "statement": stmt,
                    "ref_source": "12sl_statements", "n": int(m[col].notna().sum()),
                    "prev_ruler": float(m[col].dropna().astype(bool).mean()) if m[col].notna().any() else np.nan,
                    "prev_ref": np.nan, "agree_rate": np.nan, "cohen_kappa": np.nan,
                    "sensitivity": np.nan, "specificity": np.nan,
                    "note": "no_12sl_statement_acronym",
                })
                continue
            code_set = set(codes)
            sub = m[m[col].notna()]
            a = sub[col].astype(bool).to_numpy()
            b = np.asarray([bool(c & code_set) for c in sub["_codes"]], dtype=bool)
            st = cohen_kappa_and_rates(a, b)
            rows.append({
                "comparison": comp_name, "statement": stmt,
                "ref_source": "12sl_statements", "n": st["n"],
                "prev_ruler": st["prev_a"], "prev_ref": st["prev_b"],
                "agree_rate": st["agree_rate"], "cohen_kappa": st["cohen_kappa"],
                "sensitivity": st["sensitivity"], "specificity": st["specificity"],
                "note": ",".join(codes),
            })

    f12_path = plus_dir / "features" / "12sl_features.csv"
    if f12_path.is_file() and not valid_rec.empty:
        f12 = pd.read_csv(f12_path)
        m = valid_rec.merge(f12, on="ecg_id", how="inner")
        checks = []
        if "QRS_Dur_Global" in m.columns:
            checks.append((
                "wide_qrs_vs_12sl_qrs_dur_120", "wide_qrs", "12SL QRS_Dur_Global >= 120",
                pd.to_numeric(m["QRS_Dur_Global"], errors="coerce") >= 120.0,
            ))
        if {"S_Amp_V1", "R_Amp_V5", "R_Amp_V6"}.issubset(m.columns):
            s_v1 = -pd.to_numeric(m["S_Amp_V1"], errors="coerce").fillna(0.0)
            r_lat = np.fmax(
                pd.to_numeric(m["R_Amp_V5"], errors="coerce").fillna(0.0),
                pd.to_numeric(m["R_Amp_V6"], errors="coerce").fillna(0.0),
            )
            valid_lvh = m["S_Amp_V1"].notna() & (m["R_Amp_V5"].notna() | m["R_Amp_V6"].notna())
            cond = pd.Series(np.where(valid_lvh, (s_v1 + r_lat) >= 3.5, np.nan), index=m.index)
            checks.append((
                "lvh_vs_12sl_sokolow_3p5", "left_ventricular_hypertrophy",
                "12SL (-S_Amp_V1) + max(R_Amp_V5, R_Amp_V6) >= 3.5", cond,
            ))
        if "R_Amp_V3" in m.columns:
            r3 = pd.to_numeric(m["R_Amp_V3"], errors="coerce")
            cond_pr = pd.Series(np.where(r3.notna(), r3 < 0.30, np.nan), index=m.index)
            checks.append((
                "poor_r_vs_12sl_rv3_0p3", "poor_r_wave_progression",
                "12SL R_Amp_V3 < 0.30", cond_pr,
            ))
        for comp_name, stmt, desc, ref_series in checks:
            col = f"full_{stmt}"
            valid = m[col].notna() & ref_series.notna()
            a = m.loc[valid, col].astype(bool).to_numpy()
            b = ref_series.loc[valid].astype(bool).to_numpy()
            st = cohen_kappa_and_rates(a, b)
            rows.append({
                "comparison": comp_name, "statement": stmt,
                "ref_source": "12sl_features", "n": st["n"],
                "prev_ruler": st["prev_a"], "prev_ref": st["prev_b"],
                "agree_rate": st["agree_rate"], "cohen_kappa": st["cohen_kappa"],
                "sensitivity": st["sensitivity"], "specificity": st["specificity"],
                "note": desc,
            })

    return pd.DataFrame(rows), STATEMENT_12SL_MAPPING
