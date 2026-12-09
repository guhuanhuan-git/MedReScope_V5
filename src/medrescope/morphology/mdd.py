"""Measurement noise floor: the minimum detectable difference (MDD).

Analysis plan §6.4.3 / brief item M6. Every effect size in the paper is compared
against a number that says how much difference this ruler can resolve at all.

The construction: take a real record, split its accepted beats into two
interleaved halves, build one median beat from each half, measure both with the
*same* code that measures real-vs-generated pairs, and look at the disagreement.
Whatever the two halves disagree about, no model effect of that size can be
believed.

Two sources of disagreement are separated:

* ``st_abs_diff`` / ``t_discordant`` / ``qrs_ratio`` are measured with each
  half's own delineation (the honest reproducibility figure).
* ``jitter_ms`` is the difference in the J point between the two halves, i.e.
  how much of the disagreement is delineation instability rather than noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .features import (
    MorphologyResult,
    _ms,
    build_median_beat,
    detect_rpeaks_with_meta,
    measure_median_beats,
)
from .interpretation import Interpretation, interpret


@dataclass
class HalfSplitResult:
    ok: bool
    reason: str
    n_beats: int
    st_abs_diff: np.ndarray      # (L,) mV
    t_discordant: np.ndarray     # (L,) float in {0,1}, nan if not comparable
    qrs_ratio: np.ndarray        # (L,) half_b / half_a
    jitter_ms: float
    qrs_dur_ms: float


@dataclass
class HalfSplitStatementsResult:
    ok: bool
    reason: str
    n_beats: int
    half_split: HalfSplitResult
    interp_a: Interpretation | None = None
    interp_b: Interpretation | None = None


def _median_at(x: np.ndarray, peaks: np.ndarray, pre: int, post: int) -> np.ndarray:
    segs = [x[:, p - pre : p + post + 1] for p in peaks]
    return np.median(np.stack(segs, axis=0), axis=0)


def _split_median_beats(
    x: np.ndarray, fs: float, lead_names: List[str], cfg, seed: int = 0
) -> Tuple[str, int, MorphologyResult | None]:
    x = np.asarray(x, dtype=float)
    i_idx = list(lead_names).index("I")

    peaks, _ = detect_rpeaks_with_meta(x[i_idx], fs, cfg)
    pre_ms, post_ms = cfg.get("morphology.median_beat_ms")
    pre, post = _ms(fs, -pre_ms), _ms(fs, post_ms)
    _, used, _ = build_median_beat(x, peaks, fs, pre_ms, post_ms,
                                   cfg.get("qc.rr_outlier_fraction"),
                                   cfg.get("qc.min_valid_beats"))
    min_beats = int(cfg.get("qc.min_beats_for_half_split"))
    if used.size < 2 * min_beats:
        return "too_few_beats", int(used.size), None

    order = np.random.default_rng(seed).permutation(used.size)
    half_a = np.sort(used[order[0::2]])
    half_b = np.sort(used[order[1::2]])
    med_a = _median_at(x, half_a, pre, post)
    med_b = _median_at(x, half_b, pre, post)

    res = measure_median_beats(np.stack([med_a, med_b]), fs, lead_names, cfg)
    if not (res.delineation_ok[0] and res.delineation_ok[1]):
        return "delineation_failed", int(used.size), None
    return "", int(used.size), res


def _half_result_from_morph(
    n_beats: int, res: MorphologyResult, cfg
) -> HalfSplitResult:
    st = np.abs(res.st60[0] - res.st60[1])
    pa, pb = res.t_polarity[0], res.t_polarity[1]
    comparable = (pa != 0) & (pb != 0)
    tdisc = np.where(comparable, (pa != pb).astype(float), np.nan)
    amp_a, amp_b = res.qrs_amp[0], res.qrs_amp[1]
    usable = np.isfinite(amp_a) & np.isfinite(amp_b) & (amp_a >= cfg.get("metrics.qrs_min_amp_mv"))
    ratio = np.where(usable, amp_b / np.where(usable, amp_a, 1.0), np.nan)

    return HalfSplitResult(
        ok=True,
        reason="",
        n_beats=int(n_beats),
        st_abs_diff=st,
        t_discordant=tdisc,
        qrs_ratio=ratio,
        jitter_ms=float(abs(res.j_point_ms[0] - res.j_point_ms[1])),
        qrs_dur_ms=float(np.nanmean([res.qrs_duration_ms[0], res.qrs_duration_ms[1]])),
    )


def half_split(x: np.ndarray, fs: float, lead_names: List[str], cfg,
               seed: int = 0) -> HalfSplitResult:
    """Measure one record twice, on two disjoint halves of its beats."""
    x = np.asarray(x, dtype=float)
    nan = np.full(x.shape[0], np.nan)
    reason, n_beats, res = _split_median_beats(x, fs, lead_names, cfg, seed=seed)
    if res is None:
        return HalfSplitResult(False, reason, n_beats, nan, nan, nan, np.nan, np.nan)
    return _half_result_from_morph(n_beats, res, cfg)


def half_split_with_statements(
    x: np.ndarray,
    fs: float,
    lead_names: List[str],
    age,
    sex,
    cfg,
    seed: int = 0,
) -> HalfSplitStatementsResult:
    """Run half-split reproducibility and 7-statement interpretation on both halves."""
    x = np.asarray(x, dtype=float)
    nan = np.full(x.shape[0], np.nan)
    reason, n_beats, res = _split_median_beats(x, fs, lead_names, cfg, seed=seed)
    if res is None:
        hr = HalfSplitResult(False, reason, n_beats, nan, nan, nan, np.nan, np.nan)
        return HalfSplitStatementsResult(False, reason, n_beats, hr, None, None)
    hr = _half_result_from_morph(n_beats, res, cfg)
    interps = interpret(res, age, sex, cfg)
    return HalfSplitStatementsResult(True, "", n_beats, hr, interps[0], interps[1])


def summarise(results: List[HalfSplitResult], quantiles=(0.5, 0.9, 0.95)) -> Dict[str, object]:
    """Aggregate half-split results into the MDD table.

    ST MDD is the quantile of the per-record mean absolute difference across
    leads, which is the quantity the paper reports as "ST error". The per-lead
    quantile is returned too, for the sensitivity analysis.
    """
    ok = [r for r in results if r.ok]
    out: Dict[str, object] = {
        "n_records": len(results),
        "n_ok": len(ok),
        "n_failed": len(results) - len(ok),
        "failure_reasons": {},
    }
    reasons: Dict[str, int] = {}
    for r in results:
        if not r.ok:
            reasons[r.reason] = reasons.get(r.reason, 0) + 1
    out["failure_reasons"] = reasons
    if not ok:
        return out

    st = np.stack([r.st_abs_diff for r in ok])            # (n, L)
    st_rec = np.nanmean(st, axis=1)
    for q in quantiles:
        out[f"st_abs_mean_p{int(q * 100)}"] = float(np.nanpercentile(st_rec, q * 100))
    out["st_abs_mean_median"] = float(np.nanmedian(st_rec))
    out["st_abs_lead_p95"] = float(np.nanpercentile(st, 95))

    t = np.stack([r.t_discordant for r in ok])
    rec_disc = np.nanmean(t, axis=1)
    out["t_discordance_median"] = float(np.nanmedian(rec_disc))
    out["t_discordance_p95_records"] = float(np.nanpercentile(rec_disc, 95))

    q = np.stack([r.qrs_ratio for r in ok])
    dev = np.abs(q - 1.0)
    rec_dev = np.nanmedian(dev, axis=1)
    for qq in quantiles:
        out[f"qrs_ratio_dev_p{int(qq * 100)}"] = float(np.nanpercentile(rec_dev, qq * 100))

    jit = np.array([r.jitter_ms for r in ok])
    dur = np.array([r.qrs_dur_ms for r in ok])
    out["jitter_ms_median"] = float(np.nanmedian(jit))
    out["jitter_ms_p95"] = float(np.nanpercentile(jit, 95))
    out["qrs_duration_median_ms"] = float(np.nanmedian(dur))
    out["n_beats_median"] = float(np.median([r.n_beats for r in ok]))
    return out
