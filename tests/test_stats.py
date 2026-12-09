"""Known-answer and calibration tests for the statistics module."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats as sps

from medrescope.stats.paired import (
    cluster_bootstrap_ci,
    format_p,
    hierarchical_bootstrap_ci,
    holm,
    jonckheere_terpstra,
    mcnemar_paired,
    paired_bootstrap_ci,
    paired_wilcoxon,
    wilson_ci,
)
from medrescope.stats.auc import auc_diff_bootstrap_ci, delong_test, roc_auc


def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests

    p = [0.001, 0.02, 0.04, 0.2, 0.5]
    expected = multipletests(p, method="holm")[1]
    assert np.allclose(holm(p)["p_adjusted"], expected)


def test_wilson_matches_statsmodels():
    from statsmodels.stats.proportion import proportion_confint

    k, n = 37, 120
    lo, hi = proportion_confint(k, n, method="wilson")
    ci = wilson_ci(k, n)
    assert ci["lo"] == pytest.approx(lo, abs=1e-10)
    assert ci["hi"] == pytest.approx(hi, abs=1e-10)


def test_mcnemar_exact_matches_statsmodels():
    from statsmodels.stats.contingency_tables import mcnemar

    b, c = 7, 2
    table = [[10, b], [c, 10]]
    expected = mcnemar(table, exact=True).pvalue
    assert mcnemar_paired(b, c)["p_value"] == pytest.approx(expected, rel=1e-10)


def test_paired_wilcoxon_matches_scipy():
    rng = np.random.default_rng(0)
    x = rng.normal(0.1, 1.0, 50)
    y = rng.normal(0.0, 1.0, 50)
    assert paired_wilcoxon(x, y)["p_value"] == pytest.approx(sps.wilcoxon(x, y).pvalue)


def test_paired_bootstrap_ci_reasonable():
    rng = np.random.default_rng(1)
    d = rng.normal(0.5, 1.0, 400)
    ci = paired_bootstrap_ci(d, np.zeros_like(d), n_boot=2000, rng=rng)
    assert ci["lo"] < ci["estimate"] < ci["hi"]
    assert abs(ci["estimate"] - 0.5) < 0.15


def test_cluster_bootstrap_coverage():
    """Confidence interval must cover the truth at close to the nominal rate."""
    rng = np.random.default_rng(7)
    hits, reps = 0, 60
    for _ in range(reps):
        n_clusters = 40
        sizes = rng.integers(1, 4, size=n_clusters)
        clusters = np.repeat(np.arange(n_clusters), sizes)
        # strong intra-cluster correlation: cluster-level random effect
        effect = rng.normal(0.0, 1.0, n_clusters)
        values = effect[clusters] + rng.normal(0.0, 0.2, clusters.size)
        ci = cluster_bootstrap_ci(values, clusters, n_boot=400, rng=rng)
        hits += int(ci["lo"] <= 0.0 <= ci["hi"])
    assert 0.80 <= hits / reps <= 1.0


def test_hierarchical_bootstrap_runs_and_brackets_estimate():
    rng = np.random.default_rng(3)
    seeds, rows = 5, 120
    vals = rng.normal(0.2, 0.3, size=(seeds, rows))
    clusters = np.arange(rows)
    ci = hierarchical_bootstrap_ci(vals, clusters, n_boot=300, rng=rng)
    assert ci["lo"] <= ci["estimate"] <= ci["hi"]


def test_hierarchical_bootstrap_handles_nan_cells():
    rng = np.random.default_rng(13)
    vals = rng.normal(0.5, 0.2, size=(3, 80))
    vals[0, 5] = np.nan
    vals[2, 17] = np.nan
    ci = hierarchical_bootstrap_ci(vals, np.arange(80), n_boot=300, rng=rng)
    assert np.isfinite(ci["estimate"]) and np.isfinite(ci["lo"]) and np.isfinite(ci["hi"])
    assert ci["lo"] <= ci["estimate"] <= ci["hi"]


def test_de_long_auc_matches_sklearn():
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, 300)
    a = rng.normal(y * 0.8, 1.0)
    b = rng.normal(y * 0.2, 1.0)
    res = delong_test(y, a, b)
    assert res["auc_a"] == pytest.approx(roc_auc(y, a), abs=1e-10)
    assert res["auc_b"] == pytest.approx(roc_auc(y, b), abs=1e-10)
    assert res["delta"] > 0
    assert res["p_value"] < 1e-3


def test_de_long_null_calibration():
    """Under the null the paired test should reject ~5% of the time."""
    rng = np.random.default_rng(5)
    rejections = 0
    reps = 300
    for _ in range(reps):
        y = rng.integers(0, 2, 120)
        a = rng.normal(0, 1, 120)
        b = rng.normal(0, 1, 120)
        if delong_test(y, a, b)["p_value"] < 0.05:
            rejections += 1
    rate = rejections / reps
    assert 0.01 <= rate <= 0.11, f"type-I rate {rate}"


def test_de_long_identical_scores():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 100)
    a = rng.normal(0, 1, 100)
    res = delong_test(y, a, a.copy())
    assert res["delta"] == pytest.approx(0.0)
    assert res["p_value"] == pytest.approx(1.0)


def test_auc_diff_bootstrap_ci():
    rng = np.random.default_rng(9)
    y = rng.integers(0, 2, 250)
    a = rng.normal(y * 1.0, 1.0)
    b = rng.normal(y * 0.3, 1.0)
    ci = auc_diff_bootstrap_ci(y, a, b, n_boot=300, rng=rng)
    assert ci["lo"] > 0
    assert ci["delta"] > 0


def test_jonckheere_power():
    rng = np.random.default_rng(4)
    groups = [rng.normal(k * 2.0, 1.0, 40) for k in range(4)]
    res = jonckheere_terpstra(groups, n_perm=400, rng=rng)
    assert res["p_value"] < 0.01


def test_jonckheere_no_false_positive():
    """Permutation null is centred on 0, so a no-trend dataset must not reject."""
    rng = np.random.default_rng(6)
    base = rng.normal(0, 1.0, 40)
    res = jonckheere_terpstra([base] * 4, n_perm=200, rng=rng)
    assert res["statistic"] == 0.0
    assert res["p_value"] > 0.05


def test_format_p_floor():
    assert format_p(0.0) == "< 1e-16"
    assert format_p(1e-40) == "< 1e-16"
    assert format_p(3.1e-12).startswith("3.10e-12")


def test_no_nan_imputation_in_pairing():
    x = np.array([1.0, np.nan, 3.0])
    y = np.array([0.0, 0.0, 1.0])
    res = paired_wilcoxon(x, y)
    assert res["n"] == 2
