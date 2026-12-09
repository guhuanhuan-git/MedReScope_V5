"""Clinical statements read from one median-beat measurement.

This is the only place a voltage becomes a statement. Every cohort, every
generator and the certify-or-measure layer call ``interpret``. The thresholds
are the Fourth Universal Definition where it gives one, and are labelled as
research-operational where it does not. They live in ``configs/base.yaml``
under ``interpretation``.

Statements are refused below 250 Hz. A 30 ms Q wave is three samples at 100 Hz,
which is not a measurement.

A statement is ``True``, ``False``, or ``None``. ``None`` means the leads it
needs were not measurable. It is never counted as absent and never counted as
present: later discordance (fabricated / masked) skips ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .features import MorphologyResult

STATEMENTS = (
    "st_elevation",
    "st_depression",
    "t_wave_inversion",
    "pathological_q",
    "wide_qrs",
    "left_ventricular_hypertrophy",
    "poor_r_wave_progression",
)

TERRITORIAL = (
    "st_elevation",
    "st_depression",
    "t_wave_inversion",
    "pathological_q",
)


@dataclass
class Statement:
    name: str
    present: bool | None
    territories: Dict[str, bool | None] = field(default_factory=dict)
    value: float | None = None
    threshold_note: str = ""


@dataclass
class Interpretation:
    statements: Dict[str, Statement]
    fs: float
    sex: str | None
    age: float | None
    threshold_note: str

    def present(self, name: str) -> bool | None:
        return self.statements[name].present


def interpret(morph: MorphologyResult, age, sex, cfg) -> List[Interpretation]:
    """One interpretation per record in ``morph``."""
    min_fs = float(cfg.get("interpretation.min_fs_hz"))
    if float(morph.fs) + 1e-6 < min_fs:
        raise ValueError(
            f"statements require >= {min_fs:.0f} Hz median beats "
            f"(got {morph.fs:.0f} Hz); 100 Hz cannot resolve a 30 ms Q wave"
        )
    n = int(morph.st_j.shape[0])
    ages = _broadcast(age, n)
    sexes = _broadcast(sex, n)
    pairs = _territory_pairs(cfg)
    out = []
    for k in range(n):
        parsed_sex = parse_sex(sexes[k], cfg)
        parsed_age = _age(ages[k])
        note = _threshold_note(parsed_age, parsed_sex, cfg)
        out.append(Interpretation(
            statements=_one(morph, k, parsed_age, parsed_sex, pairs, cfg, note),
            fs=float(morph.fs),
            sex=parsed_sex,
            age=parsed_age,
            threshold_note=note,
        ))
    return out


def statement_error_rates(real_present: np.ndarray, generated_present: np.ndarray,
                          assessable: np.ndarray) -> Dict[str, float]:
    """Fabrication and masking rates over assessable statements.

    ``real_present`` / ``generated_present`` are boolean. A statement that is
    unmeasured on either side is not assessable and is left out of both the
    numerator and the denominator. Rates are NaN when nothing is assessable;
    they are never filled in with zero.
    """
    real = np.asarray(real_present, dtype=bool)
    gen = np.asarray(generated_present, dtype=bool)
    ok = np.asarray(assessable, dtype=bool)
    if real.shape != gen.shape or real.shape != ok.shape:
        raise ValueError("real, generated and assessable must share a shape")
    n = int(ok.sum())
    if n == 0:
        return {"n": 0, "fabricated": float("nan"), "masked": float("nan"),
                "concordant": float("nan")}
    fabricated = int((ok & ~real & gen).sum())
    masked = int((ok & real & ~gen).sum())
    concordant = n - fabricated - masked
    return {
        "n": n,
        "fabricated": fabricated / n,
        "masked": masked / n,
        "concordant": concordant / n,
    }


def discordance(real: Interpretation, generated: Interpretation) -> Dict[str, str]:
    """Per statement: concordant, fabricated (absent→present), masked (present→absent),
    or unassessable when either side could not be read.
    """
    out = {}
    for name in STATEMENTS:
        a = real.statements[name].present
        b = generated.statements[name].present
        if a is None or b is None:
            out[name] = "unassessable"
        elif (not a) and b:
            out[name] = "fabricated"
        elif a and (not b):
            out[name] = "masked"
        else:
            out[name] = "concordant"
    return out


# --------------------------------------------------------------------------
def _one(morph, k, age, sex, pairs, cfg, note) -> Dict[str, Statement]:
    names = list(morph.lead_names)
    stj = _col(morph.st_j, k, names)
    st60 = _col(morph.st60, k, names)
    tamp = _col(morph.t_amp, k, names)
    ramp = _col(morph.r_amp, k, names)
    sdep = _col(morph.s_depth_mv, k, names)
    qdur = _col(morph.q_dur_ms, k, names)
    qdep = _col(morph.q_depth_mv, k, names)
    qs = _col_bool(morph.qs, k, names)

    ste = {lead: _ste(lead, stj[lead], age, sex, cfg) for lead in names}
    std = {lead: _std(stj[lead], st60[lead], cfg) for lead in names}
    tinv = {lead: _tinv(tamp[lead], ramp[lead], sdep[lead], cfg) for lead in names}
    qw = {lead: _qflag(lead, qdur[lead], qdep[lead], qs[lead], cfg) for lead in names}

    statements = {
        "st_elevation": _territorial("st_elevation", ste, pairs, note),
        "st_depression": _territorial("st_depression", std, pairs, ""),
        "t_wave_inversion": _territorial("t_wave_inversion", tinv, pairs, ""),
        "pathological_q": _territorial("pathological_q", qw, pairs, ""),
        "wide_qrs": _wide(morph, k, cfg),
        "left_ventricular_hypertrophy": _lvh(sdep, ramp, cfg),
        "poor_r_wave_progression": _poor_r(ramp, cfg),
    }
    return statements


def _territorial(name, flags, pairs, note) -> Statement:
    territories: Dict[str, bool | None] = {}
    any_true = False
    any_known = False
    for terr, plist in pairs.items():
        decided = []
        for a, b in plist:
            fa, fb = flags.get(a), flags.get(b)
            if fa is None or fb is None:
                decided.append(None)
            else:
                decided.append(bool(fa and fb))
        if any(d is True for d in decided):
            territories[terr] = True
            any_true = True
            any_known = True
        elif any(d is False for d in decided):
            territories[terr] = False
            any_known = True
        else:
            territories[terr] = None
    if any_true:
        present: bool | None = True
    elif any_known:
        present = False
    else:
        present = None
    return Statement(name=name, present=present, territories=territories, threshold_note=note)


def _ste(lead, st_j, age, sex, cfg):
    if st_j is None or not np.isfinite(st_j):
        return None
    return bool(float(st_j) >= _ste_threshold(lead, age, sex, cfg))


def _ste_threshold(lead: str, age, sex, cfg) -> float:
    block = cfg.get("interpretation.st_elevation")
    if lead not in ("V2", "V3"):
        return float(block["other_mv"])
    if sex is None or age is None:
        return float(block["missing_demo_v2v3_mv"])
    if sex == "female":
        return float(block["v2v3_female_mv"])
    if age < float(block["male_age_cut"]):
        return float(block["v2v3_male_lt40_mv"])
    return float(block["v2v3_male_ge40_mv"])


def _std(st_j, st60, cfg):
    if st_j is None or st60 is None or not (np.isfinite(st_j) and np.isfinite(st60)):
        return None
    block = cfg.get("interpretation.st_depression")
    depth = -float(st_j)
    slope = float(st60) - float(st_j)
    return bool(depth >= float(block["min_mv"]) and slope <= float(block["max_upslope_mv"]))


def _tinv(t_amp, r_amp, s_depth, cfg):
    if any(v is None or not np.isfinite(v) for v in (t_amp, r_amp, s_depth)):
        return None
    if float(s_depth) <= 0:
        dominant = float(r_amp) > 0
    else:
        dominant = (float(r_amp) / float(s_depth)) > 1.0
    depth = float(cfg.get("interpretation.t_inversion.min_depth_mv"))
    return bool(dominant and float(t_amp) <= -depth)


def _qflag(lead, q_dur, q_depth, is_qs, cfg):
    if q_dur is None or q_depth is None or not (np.isfinite(q_dur) and np.isfinite(q_depth)):
        return None
    block = cfg.get("interpretation.q_wave")
    if lead in ("V2", "V3"):
        return bool(is_qs or float(q_dur) >= float(block["v2v3_min_ms"]))
    return bool(
        float(q_dur) >= float(block["other_min_ms"])
        and float(q_depth) >= float(block["other_min_depth_mv"])
    )


def _wide(morph, k, cfg) -> Statement:
    dur = float(morph.qrs_duration_ms[k])
    ok = bool(morph.delineation_ok[k]) and np.isfinite(dur)
    if not ok:
        return Statement("wide_qrs", None)
    thr = float(cfg.get("interpretation.wide_qrs_ms"))
    return Statement("wide_qrs", bool(dur >= thr), value=dur)


def _lvh(sdep, ramp, cfg) -> Statement:
    needed = (sdep.get("V1"), ramp.get("V5"), ramp.get("V6"))
    if any(v is None or not np.isfinite(v) for v in needed):
        return Statement("left_ventricular_hypertrophy", None)
    index = float(needed[0]) + max(float(needed[1]), float(needed[2]))
    thr = float(cfg.get("interpretation.sokolow_lyon_mv"))
    return Statement("left_ventricular_hypertrophy", bool(index >= thr), value=index)


def _poor_r(ramp, cfg) -> Statement:
    r = ramp.get("V3")
    if r is None or not np.isfinite(r):
        return Statement("poor_r_wave_progression", None)
    thr = float(cfg.get("interpretation.poor_r_v3_mv"))
    return Statement("poor_r_wave_progression", bool(float(r) <= thr), value=float(r))


def _threshold_note(age, sex, cfg) -> str:
    if sex is None or age is None:
        return "V2-V3 ST elevation uses the conservative threshold because age or sex is missing"
    return ""


def parse_sex(sex, cfg) -> str | None:
    if sex is None:
        return None
    if isinstance(sex, float) and not np.isfinite(sex):
        return None
    codes = cfg.get("interpretation.sex_codes")
    for label, accepted in codes.items():
        if sex in accepted or str(sex) in {str(a) for a in accepted}:
            return label
    return None


def _age(age):
    if age is None:
        return None
    try:
        value = float(age)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _broadcast(value, n: int) -> list:
    if isinstance(value, (str, bytes)) or np.isscalar(value) or value is None:
        return [value] * n
    arr = list(value)
    if len(arr) != n:
        raise ValueError(f"expected {n} ages/sexes, got {len(arr)}")
    return arr


def _territory_pairs(cfg) -> Dict[str, List[tuple]]:
    raw = cfg.get("interpretation.territories")
    return {name: [tuple(pair) for pair in pairs] for name, pairs in raw.items()}


def _col(arr, k, names) -> Dict[str, float | None]:
    if arr is None:
        return {name: None for name in names}
    return {name: float(arr[k, i]) for i, name in enumerate(names)}


def _col_bool(arr, k, names) -> Dict[str, bool]:
    if arr is None:
        return {name: False for name in names}
    return {name: bool(arr[k, i]) for i, name in enumerate(names)}
