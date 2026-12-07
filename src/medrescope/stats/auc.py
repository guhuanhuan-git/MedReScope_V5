"""Discrimination metrics with paired inference (DeLong + cluster bootstrap)."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats as sps


def roc_auc(y_true, scores) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    good = np.isfinite(s)
    y, s = y[good], s[good]
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def auprc(y_true, scores) -> float:
    from sklearn.metrics import average_precision_score
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    good = np.isfinite(s)
    y, s = y[good], s[good]
    if y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, s))


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = z.size
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def _fast_delong(preds: np.ndarray, n_pos: int):
    """Sun & Xu (2014) fast DeLong. ``preds`` is (k, n) with positives first."""
    k, n = preds.shape
    m = int(n_pos)
    nn = n - m
    pos = preds[:, :m]
    neg = preds[:, m:]
    tx = np.vstack([_midrank(pos[r]) for r in range(k)])
    ty = np.vstack([_midrank(neg[r]) for r in range(k)])
    tz = np.vstack([_midrank(preds[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / (m * nn) - (m + 1.0) / (2.0 * nn)
    v01 = (tz[:, :m] - tx) / nn
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01) if k > 1 else np.atleast_2d(np.var(v01, ddof=1))
    sy = np.cov(v10) if k > 1 else np.atleast_2d(np.var(v10, ddof=1))
    return aucs, sx / m + sy / nn


def delong_test(y_true, scores_a, scores_b) -> Dict[str, float]:
    """Paired AUC comparison on the same subjects."""
    y = np.asarray(y_true).astype(int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    good = np.isfinite(a) & np.isfinite(b)
    y, a, b = y[good], a[good], b[good]
    m = int(y.sum())
    n = int(y.size)
    if m < 2 or n - m < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "delta": float("nan"),
                "z": float("nan"), "p_value": float("nan")}
    order = np.argsort(-y, kind="mergesort")
    preds = np.vstack([a[order], b[order]])
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    delta = float(aucs[0] - aucs[1])
    if var <= 0:
        z = 0.0 if abs(delta) < 1e-12 else float(np.sign(delta) * np.inf)
    else:
        z = delta / float(np.sqrt(var))
    p = float(2 * sps.norm.sf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta": delta,
            "z": z, "p_value": p, "se": float(np.sqrt(max(var, 0.0)))}


def auc_diff_bootstrap_ci(y_true, scores_a, scores_b, clusters=None,
                          n_boot: int = 2000, alpha: float = 0.05,
                          rng: np.random.Generator | None = None) -> Dict[str, float]:
    """Cluster-aware bootstrap CI for the AUC difference (same subjects)."""
    y = np.asarray(y_true).astype(int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    rng = rng if rng is not None else np.random.default_rng(0)
    if clusters is None:
        groups = [np.arange(y.size)]
        weights = np.ones(1, dtype=int)
    else:
        c = np.asarray(clusters)
        uniq, inv = np.unique(c, return_inverse=True)
        groups = [np.where(inv == u)[0] for u in range(uniq.size)]
        weights = np.ones(uniq.size, dtype=int)
    deltas = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups)) if clusters is not None else None
        if clusters is None:
            idx = rng.integers(0, y.size, size=y.size)
        else:
            idx = np.concatenate([groups[p] for p in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        deltas.append(roc_auc(yy, a[idx]) - roc_auc(yy, b[idx]))
    if not deltas:
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan")}
    lo, hi = np.percentile(deltas, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"delta": float(np.mean(deltas)), "lo": float(lo), "hi": float(hi),
            "n_boot": len(deltas), "n_clusters": int(len(groups))}
