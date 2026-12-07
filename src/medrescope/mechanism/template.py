"""Mechanism analysis: is the auxiliary loss imprinting a class template?

Rebuilt from scratch because V4's version could not fail (C4): it averaged ten
seconds of raw signal across cases without beat alignment, producing something
close to a flat line, so a cosine near zero was a property of the construction
rather than evidence about the model.

Here the template is beat-aligned (median beat per class minus the NORM median
beat), each record is compared against the template of *its own* class, and the
null distribution comes from shuffling class labels. Nothing is claimed unless a
positive control -- a template of known amplitude added to the reconstruction --
is detected with high power at the amplitudes being reasoned about.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


def place_template(template: np.ndarray, peaks: Sequence[int], length: int,
                   r_offset: int) -> np.ndarray:
    """Stamp a beat-aligned template at each R peak. ``template`` is (>=1, W)."""
    tpl = np.atleast_2d(np.asarray(template, dtype=float))
    L, W = tpl.shape
    out = np.zeros((L, length), dtype=float)
    for p in np.asarray(peaks, dtype=int):
        lo, hi = int(p) - r_offset, int(p) - r_offset + W
        a, b = max(0, lo), min(length, hi)
        if b <= a:
            continue
        out[:, a:b] = tpl[:, a - lo : b - lo]
    return out


def class_templates(median_beats: Dict[int, np.ndarray], norm_label: int = 0) -> Dict[int, np.ndarray]:
    """Difference template per class: class median beat minus the NORM median beat."""
    if norm_label not in median_beats:
        raise KeyError("NORM template is required as the reference")
    ref = np.asarray(median_beats[norm_label], dtype=float)
    return {k: np.asarray(v, dtype=float) - ref for k, v in median_beats.items() if k != norm_label}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


@dataclass
class ImprintTest:
    observed: float
    null_mean: float
    null_q95: float
    p_value: float
    n_records: int
    n_permutations: int

    def detected(self, alpha: float = 0.05) -> bool:
        return self.p_value < alpha


def _statistic(deltas: np.ndarray, templates: Sequence[np.ndarray | None],
               labels: np.ndarray, peaks_per_record: Sequence[Sequence[int]],
               r_offset: int) -> float:
    """Mean cosine between each record's Δ and its own class template, placed at
    that record's R peaks.

    Placing the beat template at the record's beats is what makes this a test of
    imprinting rather than of global similarity: V4 compared whole-record averages
    without alignment, so its statistic was structurally near zero (C4).
    """
    vals = []
    for i, (d, c) in enumerate(zip(deltas, labels)):
        t = templates[int(c)]
        if t is None:
            continue
        pat = place_template(t, peaks_per_record[i], d.shape[-1], r_offset)
        vals.append(cosine(d, pat))
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    return float(np.mean(vals)) if vals.size else float("nan")


def imprint_test(deltas: np.ndarray, templates: Sequence[np.ndarray | None],
                 labels: np.ndarray, peaks_per_record: Sequence[Sequence[int]],
                 r_offset: int, n_permutations: int = 1000,
                 seed: int = 0) -> ImprintTest:
    """Compare Δ = ŷ_aux − ŷ_L1 against each record's own class template.

    ``deltas`` is (n, L, T); ``templates[c]`` is the beat-aligned (L, W) pattern for
    class ``c``, or None where no template exists (those records are skipped, and
    the null distribution is built from the same records, so the comparison stays
    like for like).
    """
    labels = np.asarray(labels, dtype=int)
    observed = _statistic(deltas, templates, labels, peaks_per_record, r_offset)
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    for k in range(n_permutations):
        null[k] = _statistic(deltas, templates, rng.permutation(labels),
                             peaks_per_record, r_offset)
    null = null[np.isfinite(null)]
    if null.size == 0:
        raise ValueError("no finite null statistics; templates or deltas are degenerate")
    p = (1.0 + float(np.sum(null >= observed))) / (1.0 + null.size)
    return ImprintTest(observed=observed, null_mean=float(null.mean()),
                       null_q95=float(np.percentile(null, 95)), p_value=p,
                       n_records=int(labels.size), n_permutations=int(null.size))


def positive_control(deltas: np.ndarray, templates: Sequence[np.ndarray | None],
                     labels: np.ndarray, peaks_per_record: Sequence[Sequence[int]],
                     r_offset: int, amplitudes: Sequence[float] = (0.0, 0.1, 0.25, 0.5),
                     n_permutations: int = 200, n_sims: int = 20,
                     noise_fraction: float = 0.05, seed: int = 0) -> Dict[float, float]:
    """Power of the test against a template implanted at known amplitude.

    The amplitude is relative to the record's own ||Δ||, so it means "this fraction
    of the difference between the two models is a copy of the class template".
    Returns the detection rate at each amplitude; a test that cannot detect 50% is
    not evidence of absence at 5%.
    """
    rng = np.random.default_rng(seed + 1)
    deltas = np.asarray(deltas, dtype=float)
    power: Dict[float, float] = {}
    for alpha in amplitudes:
        hits = 0
        for _ in range(n_sims):
            perturbed = deltas.copy()
            for i, (d, c) in enumerate(zip(deltas, labels)):
                t = templates[int(c)]
                if t is None or alpha == 0:
                    continue
                pat = place_template(t, peaks_per_record[i], d.shape[-1], r_offset)
                norm = np.linalg.norm(pat)
                if norm == 0:
                    continue
                scale = alpha * np.linalg.norm(d) / norm
                perturbed[i] = d + scale * pat
            noise = rng.normal(0.0, noise_fraction * max(np.std(deltas), 1e-12),
                               size=perturbed.shape)
            res = imprint_test(perturbed + noise, templates, labels,
                               peaks_per_record, r_offset,
                               n_permutations=n_permutations,
                               seed=int(rng.integers(1 << 30)))
            hits += int(res.detected())
        power[float(alpha)] = hits / float(n_sims)
    return power
