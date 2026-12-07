"""Generators, detectors and evaluators: shapes, sanity and determinism."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from medrescope.metrics.physiology import st_mae  # noqa: E402
from medrescope.models import (  # noqa: E402
    RidgeGenerator,
    TemplateGenerator,
    build_evaluator,
    build_resnet,
    build_unet,
)
from medrescope.morphology.features import detect_rpeaks, measure_morphology  # noqa: E402
from synth import synth_leads  # noqa: E402

NAMES = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
HIDDEN = ["II", "V1", "V2", "V3", "V4", "V5", "V6"]


def test_ridge_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    n, T = 4, 200
    lead1 = rng.normal(size=(n, T))
    W = rng.normal(size=(T, 7)) * 0.01
    target = np.einsum("nt,tk->nkt", lead1, W)
    gen = RidgeGenerator(alpha=1e-6, radius=1).fit(lead1, target)
    assert gen.predict(lead1).shape == target.shape
    assert np.mean(np.abs(gen.predict(lead1) - target)) < 0.05


def test_template_generator_places_beats_at_rpeaks(analytic_cfg):
    x, _ = synth_leads(st_mv=0.10, t_mv=0.20, noise_mv=0.002, seed=3)
    target = x[None, 1:, :]  # 7 hidden leads
    peaks = [detect_rpeaks(x[0], 100.0, analytic_cfg)]
    gen = TemplateGenerator(cfg=analytic_cfg, fs=100.0).fit(
        x[0][None, :], target, labels=np.array([1]), peaks_per_record=peaks)
    out = gen.predict(x[0][None, :], labels=np.array([1]), peaks_per_record=peaks)
    assert out.shape == (1, 7, x.shape[1])
    r = peaks[0][2]
    assert np.abs(out[0, 0, r - 3 : r + 4]).max() > 0.05
    assert np.abs(out[0, 0, :30]).max() < 1e-9  # quiet before the first beat


@pytest.mark.parametrize("builder,kwargs", [
    (build_unet, {"width": 8, "depth": 2}),
    (build_resnet, {"width": 8, "blocks": 2}),
])
def test_generator_forward_shapes(builder, kwargs):
    model = builder(**kwargs)
    y = model(torch.zeros(2, 1, 200))
    assert tuple(y.shape) == (2, 7, 200)


def test_aligned_evaluator_forward_shape(analytic_cfg):
    model = build_evaluator("aligned_resnet", 8, analytic_cfg)
    assert tuple(model(torch.zeros(2, 8, 200)).shape) == (2, 1)


def test_patch_transformer_handles_non_multiple_length(analytic_cfg):
    model = build_evaluator("patch_transformer", 8, analytic_cfg)
    assert tuple(model(torch.zeros(2, 8, 197)).shape) == (2, 1)


def test_seeded_init_is_reproducible():
    from medrescope.train import set_seed

    set_seed(7)
    a = list(build_unet(width=4, depth=1).parameters())[0].detach().clone()
    set_seed(7)
    b = list(build_unet(width=4, depth=1).parameters())[0].detach().clone()
    assert torch.allclose(a, b)


def test_morphology_evaluator_learns_a_separable_problem(analytic_cfg):
    """A tree on the canonical features must separate a large ST difference."""
    from medrescope.models import MorphologyClassifier

    real = np.stack([synth_leads(st_mv=0.0, t_mv=0.30, noise_mv=0.001, seed=10 + i)[0]
                     for i in range(6)])
    pos = np.stack([synth_leads(st_mv=0.20, t_mv=0.30, noise_mv=0.001, seed=20 + i)[0]
                    for i in range(6)])
    r_real = measure_morphology(real, 100.0, NAMES, analytic_cfg)
    r_pos = measure_morphology(pos, 100.0, NAMES, analytic_cfg)
    # stack the two groups into one MorphologyResult via field concatenation
    combined = _concat(r_real, r_pos)
    y = np.array([0] * 6 + [1] * 6)
    clf = MorphologyClassifier(cfg=analytic_cfg, max_iter=50, min_samples_leaf=2).fit(combined, y)
    p = clf.predict_proba(combined)
    assert p.shape == (12,)
    assert p[6:].mean() > p[:6].mean() + 0.3


def _concat(a, b):
    import dataclasses

    out = {}
    for f in dataclasses.fields(a):
        va, vb = getattr(a, f.name), getattr(b, f.name)
        if f.name in ("lead_names", "fs"):
            out[f.name] = va
        elif isinstance(va, np.ndarray) and va.shape == vb.shape:
            out[f.name] = np.concatenate([va, vb], axis=0)
        else:
            out[f.name] = va
    return type(a)(**out)
