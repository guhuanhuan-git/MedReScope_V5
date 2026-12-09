"""Objectives and the training engine (early stopping, resume markers)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from medrescope.objectives import (  # noqa: E402
    morph_weight_mask,
    recon_loss,
    total_loss,
)
from medrescope.train import (  # noqa: E402
    TrainConfig,
    UnitSpec,
    fit,
    is_done,
    mark_done,
    set_seed,
)


def _tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    pred = torch.randn(2, 7, 50, generator=g)
    target = torch.randn(2, 7, 50, generator=g)
    return pred, target


@pytest.mark.parametrize("kind", ["l1", "l2", "huber"])
def test_reconstruction_losses_are_finite_and_ordered(kind):
    pred, target = _tensors()
    val = recon_loss(pred, target, kind=kind)
    assert torch.isfinite(val)
    assert float(val) >= 0
    assert float(recon_loss(pred, pred.clone(), kind=kind)) < 1e-6


def test_unknown_objective_is_rejected():
    pred, target = _tensors()
    with pytest.raises(KeyError):
        recon_loss(pred, target, kind="perceptual")


def test_morph_weight_mask_upweights_the_st_window():
    w = morph_weight_mask([(100, 110, 160)], length=200, base=1.0, qrs_st=4.0, t_wave=2.0)
    assert w[100] == 4.0 and w[118] == 4.0       # J + 80 ms inside the QRS-ST window
    assert w[140] == 2.0                          # T wave
    assert w[10] == 1.0
    assert w.shape == (200,)


def test_morph_weighted_loss_respects_weights():
    pred = torch.zeros(1, 1, 10)
    target = torch.zeros(1, 1, 10)
    target[0, 0, 5] = 1.0
    w = np.ones(10)
    w[5] = 4.0
    weighted = recon_loss(pred, target, kind="morph_weighted", weights=torch.tensor(w))
    plain = recon_loss(pred, target, kind="l1")
    assert abs(float(weighted) - 4.0 / 13.0) < 1e-5
    assert float(weighted) != float(plain)


def test_auxiliary_term_is_added_and_can_be_switched_off():
    pred, target = _tensors()
    logits = torch.zeros(2, 1)
    y = torch.ones(2)
    base = float(recon_loss(pred, target, kind="l1"))
    off = float(total_loss(pred, target, "l1", aux_logits=logits, y=y, lam=0.0))
    on = float(total_loss(pred, target, "l1", aux_logits=logits, y=y, lam=0.5))
    assert abs(off - base) < 1e-6
    assert on > off + 0.1


def test_fit_early_stops_and_writes_artifacts(tmp_path):
    set_seed(3)
    model = torch.nn.Linear(4, 1)
    X = torch.randn(64, 4)
    Y = (X.sum(dim=1, keepdim=True) > 0).float()

    def loss_fn(m, batch):
        xb, yb = batch
        return torch.nn.functional.binary_cross_entropy_with_logits(m(xb), yb)

    train = [(X[:48], Y[:48])]
    val = [(X[48:], Y[48:])]
    tc = TrainConfig(max_epochs=5, patience=2, lr=0.1, device="cpu")
    res = fit(model, loss_fn, train, val, tc, tmp_path)
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "history.csv").is_file()
    assert res.best_epoch >= 0
    assert len(res.history) >= 1
    assert res.history[-1]["val_loss"] <= res.history[0]["val_loss"]


def test_unit_marker_roundtrip(tmp_path):
    spec = UnitSpec(arch="unet", objective="l1", lam=0.05, seed=11)
    assert not is_done(tmp_path, spec)
    mark_done(tmp_path, spec)
    assert is_done(tmp_path, spec)
    other = UnitSpec(arch="unet", objective="l1", lam=0.12, seed=11)
    assert not is_done(tmp_path, other), "a different lambda must not be treated as done"


def test_unit_name_is_filesystem_safe():
    spec = UnitSpec(arch="resnet", objective="morph_weighted", lam=0.12, seed=22,
                    detector_seed=42)
    assert "/" not in spec.name and "." not in spec.name
    assert spec.name.endswith("lam0p12_seed22_det42")


def test_auxiliary_detector_passes_gradients_to_generator_only(analytic_cfg):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "04_train_units.py"
    spec = importlib.util.spec_from_file_location("train_units_mod", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    set_seed(0)
    x = torch.randn(2, 8, 128)
    y = torch.tensor([1.0, 0.0])
    batch = {"x": x, "y": y, "idx": torch.tensor([0, 1])}

    class TinyGen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(1, 7, kernel_size=3, padding=1)

        def forward(self, z):
            return self.conv(z)

    class TinyDet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(8, 1, kernel_size=3, padding=1)

        def forward(self, z):
            return self.conv(z).mean(dim=-1)

    det = TinyDet().eval()
    for p in det.parameters():
        p.requires_grad_(False)

    gen0 = TinyGen()
    gen1 = TinyGen()
    gen1.load_state_dict(gen0.state_dict())

    out_idx = np.arange(1, 8, dtype=int)
    loss0 = mod.generator_loss_fn("l1", 0.0, det, 0, out_idx, analytic_cfg)(gen0, batch)
    loss0.backward()
    loss1 = mod.generator_loss_fn("l1", 0.5, det, 0, out_idx, analytic_cfg)(gen1, batch)
    loss1.backward()

    g0 = gen0.conv.weight.grad
    g1 = gen1.conv.weight.grad
    assert g0 is not None and g1 is not None
    assert not torch.allclose(g0, g1), "aux term did not propagate gradients to generator"
    assert all(p.grad is None for p in det.parameters())
