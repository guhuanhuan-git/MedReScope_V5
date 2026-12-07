"""Training objectives, including the diagnostic auxiliary term.

``total = recon + lam * BCE(D_aux([lead I, generator(x)]), y)``

The auxiliary detector is frozen while the generator trains; it is never updated
by this loss, so the generator cannot make the criterion easier by degrading the
detector. ``MorphWeighted`` weights the reconstruction error towards the QRS-ST-T
windows, which is the constructive alternative to diagnostic supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

OBJECTIVES = ("l1", "l2", "huber", "morph_weighted")


def recon_loss(pred, target, kind: str = "l1", huber_delta: float = 0.10,
               weights=None):
    """Reconstruction loss over (batch, leads, time) tensors."""
    import torch
    import torch.nn.functional as F

    if kind == "l1":
        return F.l1_loss(pred, target)
    if kind == "l2":
        return F.mse_loss(pred, target)
    if kind == "huber":
        return F.huber_loss(pred, target, delta=huber_delta)
    if kind == "morph_weighted":
        if weights is None:
            raise ValueError("morph_weighted needs a weight tensor")
        if weights.ndim == 2:
            weights = weights[:, None, :]
        return (torch.abs(pred - target) * weights).sum() / weights.expand_as(pred).sum()
    raise KeyError(f"unknown objective '{kind}'; have {OBJECTIVES}")


def morph_weight_mask(beat_positions: Sequence[tuple[int, int, int]], length: int,
                      base: float, qrs_st: float, t_wave: float) -> np.ndarray:
    """Per-sample weights: ``qrs_st`` over QRS onset..J+80 ms, ``t_wave`` over the T wave.

    ``beat_positions`` are ``(qrs_onset, j_point, t_end)`` sample indices of each
    beat, taken from the canonical delineation.
    """
    w = np.full(length, float(base), dtype=float)
    for onset, j, t_end in beat_positions:
        lo, hi = max(0, int(onset)), min(length, int(j) + int(0.08 * 100) + 1)
        w[lo:hi] = float(qrs_st)
        if t_end > hi:
            w[hi : min(length, int(t_end) + 1)] = float(t_wave)
    return w


@dataclass
class AuxTerm:
    lam: float
    enabled: bool = True

    def __call__(self, aux_logits, y):
        import torch.nn.functional as F

        if not self.enabled or self.lam == 0.0:
            return 0.0
        y = y.float().view(-1, 1) if y.ndim == 1 else y.float()
        return self.lam * F.binary_cross_entropy_with_logits(aux_logits, y)


def total_loss(pred, target, kind: str, aux_logits=None, y=None, lam: float = 0.0,
               weights=None, huber_delta: float = 0.10, aux_weight: float = 1.0):
    """Reconstruction + auxiliary diagnostic term."""
    loss = recon_loss(pred, target, kind=kind, huber_delta=huber_delta, weights=weights)
    if aux_logits is not None and lam:
        loss = loss + aux_weight * AuxTerm(lam=lam)(aux_logits, y)
    return loss
