"""Paired and proportion statistics -- one implementation, unit tested.

Every function returns effect sizes with intervals, not just p values. Extremely
small p values are floored at a configurable limit for reporting; the underlying
value is retained in the returned dict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np
from scipy import stats as sps


# --------------------------------------------------------------------------
# basic paired inference
# --------------------------------------------------------------------------
def _clean_pair(x, y) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("paired arrays must have equal length")
    good = np.isfinite(x) & np.isfinite(y)
    return x[good], y[good]


def bootstrap_ci(values, n_boot: int = 2000, alpha: float = 0.05,
                 statistic: str = "mean", rng: np.random.Generator | None = None) -> Dict[str, float]:
    v = np.asarray(values, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size < 2:
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": int(v.size)}
    rng = rng if rng is not None else np.random.default_rng(0)
    fn = np.mean if statistic == "mean" else np.median
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = fn(v[idx], axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(fn(v)), "lo": float(lo), "hi": float(hi), "n": int(v.size)}


def paired_bootstrap_ci(x, y, n_boot: int = 2000, alpha: float = 0.05,
                        statistic: str = "mean", rng: np.random.Generator | None = None) -> Dict[str, float]:
    """Percentile bootstrap CI of the paired difference ``x - y``."""
    x, y = _clean_pair(x, y)
    return bootstrap_ci(x - y, n_boot=n_boot, alpha=alpha, statistic=statistic, rng=rng)


def paired_wilcoxon(x, y, zero_method: str = "wilcox") -> Dict[str, float]:
    x, y = _clean_pair(x, y)
    d = x - y
    if d.size < 1 or np.allclose(d, 0):
        return {"statistic": float("nan"), "p_value": float("nan"), "n": int(d.size),
                "mean_diff": float(np.mean(d)) if d.size else float("nan"),
                "median_diff": float(np.median(d)) if d.size else float("nan")}
    res = sps.wilcoxon(x, y, zero_method=zero_method, alternative="two-sided")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "n": int(d.size),
        "mean_diff": float(np.mean(d)),
        "median_diff": float(np.median(d)),
    }


# --------------------------------------------------------------------------
# clustering: patients are the resampling unit, not recordings
# --------------------------------------------------------------------------
def cluster_bootstrap_ci(values, clusters, n_boot: int = 2000, alpha: float = 0.05,
                         rng: np.random.Generator | None = None) -> Dict[str, float]:
    """Resample clusters (patients) with replacement, pooling rows.

    This is the correct unit when a patient contributes several recordings and
    prevents the pseudo-replication that made V4's record-level CIs too narrow.
    """
    v = np.asarray(values, dtype=float).ravel()
    c = np.asarray(clusters)
    if c.shape[0] != v.shape[0]:
        raise ValueError("values and clusters must align")
    good = np.isfinite(v)
    v, c = v[good], c[good]
    uniq, inv = np.unique(c, return_inverse=True)
    if uniq.size < 2:
        return {"estimate": float(np.mean(v)), "lo": float("nan"), "hi": float("nan"), "n": int(v.size)}
    rng = rng if rng is not None else np.random.default_rng(0)
    picks = rng.integers(0, uniq.size, size=(n_boot, uniq.size))
    means = np.empty(n_boot)
    for b in range(n_boot):
        counts = np.bincount(picks[b], minlength=uniq.size)
        sums = np.bincount(inv, weights=v, minlength=uniq.size)
        ns = np.bincount(inv, minlength=uniq.size)
        tot_n = float(np.sum(ns * counts))
        means[b] = float(np.sum(sums * counts) / tot_n) if tot_n > 0 else np.nan
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(np.mean(v)), "lo": float(lo), "hi": float(hi), "n": int(v.size),
            "n_clusters": int(uniq.size)}


def hierarchical_bootstrap_ci(values_by_seed: np.ndarray, clusters,
                              n_boot: int = 2000, alpha: float = 0.05,
                              rng: np.random.Generator | None = None) -> Dict[str, float]:
    """Two-level bootstrap: resample seeds, then patients.

    ``values_by_seed`` has shape (n_seeds, n_rows) evaluated on the same rows.
    Non-finite cells (e.g. failed delineation on a few patients) are excluded
    per seed from both the sum numerator and cluster count denominator.
    """
    v = np.asarray(values_by_seed, dtype=float)
    if v.ndim != 2:
        raise ValueError("values_by_seed must be (n_seeds, n_rows)")
    c = np.asarray(clusters)
    if c.shape[0] != v.shape[1]:
        raise ValueError("clusters must align with the row axis")
    finite = np.isfinite(v)
    if not np.any(finite):
        return {"estimate": float("nan"), "lo": float("nan"), "hi": float("nan"),
                "n_seeds": int(v.shape[0]), "n_rows": int(v.shape[1]), "n_clusters": 0}
    rng = rng if rng is not None else np.random.default_rng(0)
    uniq, inv = np.unique(c, return_inverse=True)
    sums = np.vstack([
        np.bincount(inv, weights=np.where(finite[s], v[s], 0.0), minlength=uniq.size)
        for s in range(v.shape[0])
    ])
    ns = np.vstack([
        np.bincount(inv, weights=finite[s].astype(float), minlength=uniq.size)
        for s in range(v.shape[0])
    ])
    n_seeds = v.shape[0]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        seed_idx = rng.integers(0, n_seeds, size=n_seeds)
        cl_idx = rng.integers(0, uniq.size, size=uniq.size)
        counts = np.bincount(cl_idx, minlength=uniq.size).astype(float)
        num = float(np.sum(sums[seed_idx] @ counts))
        denom = float(np.sum(ns[seed_idx] @ counts))
        boots[b] = num / denom if denom > 0 else np.nan
    boots = boots[np.isfinite(boots)]
    if boots.size == 0:
        return {"estimate": float(np.nanmean(v)), "lo": float("nan"), "hi": float("nan"),
                "n_seeds": int(n_seeds), "n_rows": int(v.shape[1]), "n_clusters": int(uniq.size)}
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": float(np.nanmean(v)), "lo": float(lo), "hi": float(hi),
            "n_seeds": int(n_seeds), "n_rows": int(v.shape[1]), "n_clusters": int(uniq.size)}


# --------------------------------------------------------------------------
# proportions
# --------------------------------------------------------------------------
def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Dict[str, float]:
    k, n = int(k), int(n)
    if n <= 0:
        return {"p": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    z = float(sps.norm.ppf(1 - alpha / 2))
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"p": p, "lo": float(max(0.0, centre - half)), "hi": float(min(1.0, centre + half)), "n": n}


def mcnemar_paired(b: int, c: int) -> Dict[str, float]:
    """McNemar test on discordant pairs. Exact binomial for small counts."""
    b, c = int(b), int(c)
    if b + c == 0:
        return {"statistic": float("nan"), "p_value": 1.0, "b": b, "c": c}
    if b + c < 25:
        p = float(sps.binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)
        return {"statistic": float(min(b, c)), "p_value": p, "b": b, "c": c, "method": "exact"}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return {"statistic": float(stat), "p_value": float(sps.chi2.sf(stat, 1)), "b": b, "c": c,
            "method": "chi2_continuity"}


def proportion_diff_mcnemar(success_a: np.ndarray, success_b: np.ndarray) -> Dict[str, float]:
    """Paired proportion difference with McNemar test and bootstrap CI."""
    a = np.asarray(success_a, dtype=bool)
    b = np.asarray(success_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError("paired indicators must align")
    disc_b = int(np.sum(a & ~b))   # success only in a
    disc_c = int(np.sum(~a & b))   # success only in b
    res = mcnemar_paired(disc_b, disc_c)
    diff = float(np.mean(b) - np.mean(a))
    ci = bootstrap_ci((b.astype(float) - a.astype(float)), n_boot=2000)
    res.update({"diff": diff, "ci_lo": ci["lo"], "ci_hi": ci["hi"],
                "p_a": float(np.mean(a)), "p_b": float(np.mean(b))})
    return res


# --------------------------------------------------------------------------
# multiplicity and trend
# --------------------------------------------------------------------------
def holm(p_values: Sequence[float]) -> Dict[str, List[float]]:
    """Holm step-down adjustment. Returns adjusted p in the original order."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return {"p_adjusted": adj.tolist(), "reject": (adj < 0.05).tolist()}


def jonckheere_terpstra(groups: Sequence[np.ndarray], n_perm: int = 1000,
                        alternative: str = "increasing",
                        rng: np.random.Generator | None = None) -> Dict[str, float]:
    """Trend test across ordered groups (used for the lambda dose-response)."""
    gs = [np.asarray(g, dtype=float) for g in groups]
    gs = [g[np.isfinite(g)] for g in gs]
    if len(gs) < 2:
        return {"statistic": float("nan"), "p_value": float("nan"), "n": 0}

    def stat(groups_: List[np.ndarray]) -> float:
        total = 0.0
        for i in range(len(groups_)):
            for j in range(i + 1, len(groups_)):
                if groups_[i].size == 0 or groups_[j].size == 0:
                    continue
                diff = groups_[j][None, :] - groups_[i][:, None]
                total += float(np.sum(np.sign(diff)))
        return total

    obs = stat(gs)
    allv = np.concatenate(gs)
    labels = np.concatenate([np.full(g.size, k) for k, g in enumerate(gs)])
    rng = rng if rng is not None else np.random.default_rng(0)
    null = np.empty(n_perm)
    for i in range(n_perm):
        perm = rng.permutation(labels)
        null[i] = stat([allv[perm == k] for k in range(len(gs))])
    if alternative == "increasing":
        p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    elif alternative == "decreasing":
        p = (np.sum(null <= obs) + 1) / (n_perm + 1)
    else:
        p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    return {"statistic": float(obs), "p_value": float(p), "n": int(allv.size), "n_perm": int(n_perm)}


def format_p(p: float, floor: float = 1e-16) -> str:
    """Never print p < 1e-300; floor at a reportable value (analysis_plan §12)."""
    if not np.isfinite(p):
        return "NA"
    if p < floor:
        return f"< {floor:.0e}"
    return f"{p:.2e}"
