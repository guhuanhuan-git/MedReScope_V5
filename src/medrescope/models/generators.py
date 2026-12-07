"""Lead-I -> 7-lead generators.

Four families, all evaluated on every cohort with the identical protocol:

``ridge``      trivial baseline A: per-lead ridge regression on a window of
               Lead I. Answers "does a linear map already capture this?".
``template``   trivial baseline B: class-conditioned population median beat,
               placed at the record's own R peaks. Answers "is the deep model
               better than pasting the population mean?", which V4 never asked
               (W3).
``unet``       the convolutional baseline family V4 used.
``resnet``     a residual 1-D generator, so no conclusion hinges on one backbone.

Every generator is fit on training folds only and exposes the same
``fit``/``predict`` interface, so the training script cannot special-case one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np

HIDDEN_LEADS: Sequence[str] = ("II", "V1", "V2", "V3", "V4", "V5", "V6")


# --------------------------------------------------------------------------
# trivial baseline A: ridge
# --------------------------------------------------------------------------
@dataclass
class RidgeGenerator:
    """Windowed linear map from Lead I to the seven hidden leads."""

    alpha: float = 10.0
    radius: int = 5
    lead_names: Sequence[str] = HIDDEN_LEADS

    def _design(self, lead1: np.ndarray) -> np.ndarray:
        x = np.asarray(lead1, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        n, T = x.shape
        pad = np.pad(x, ((0, 0), (self.radius, self.radius)), mode="edge")
        feats = np.stack([pad[:, k : k + T] for k in range(2 * self.radius + 1)], axis=-1)
        return feats.reshape(n * T, 2 * self.radius + 1)

    def fit(self, lead1: np.ndarray, target: np.ndarray) -> "RidgeGenerator":
        from sklearn.linear_model import Ridge

        X = self._design(lead1)
        Y = np.asarray(target, dtype=float).transpose(0, 2, 1).reshape(-1, len(self.lead_names))
        self.model_ = Ridge(alpha=self.alpha).fit(X, Y)
        return self

    def predict(self, lead1: np.ndarray) -> np.ndarray:
        x = np.asarray(lead1, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        out = self.model_.predict(self._design(x))
        return out.reshape(x.shape[0], x.shape[1], len(self.lead_names)).transpose(0, 2, 1)


# --------------------------------------------------------------------------
# trivial baseline B: class-conditioned population template
# --------------------------------------------------------------------------
@dataclass
class TemplateGenerator:
    """Median beat per class, stamped at each R peak of Lead I.

    This is the honest null model for "patient-specific morphology": it produces
    a physiologically plausible QRS-T for the right diagnosis, and nothing about
    the individual. If a deep model cannot beat it on PhysOK, the deep model adds
    no patient-specific fidelity.
    """

    cfg: object = None
    lead_names: Sequence[str] = HIDDEN_LEADS
    fs: float = 100.0

    def fit(self, lead1: np.ndarray, target: np.ndarray, labels: np.ndarray,
            peaks_per_record: Sequence[np.ndarray]) -> "TemplateGenerator":
        from ..morphology.features import _ms

        pre_ms, post_ms = self.cfg.get("morphology.median_beat_ms")
        pre, post = _ms(self.fs, -pre_ms), _ms(self.fs, post_ms)
        self.offset_ = pre
        by_class: Dict[int, list] = {}
        for i, peaks in enumerate(peaks_per_record):
            if peaks.size == 0:
                continue
            segs = [target[i][:, p - pre : p + post + 1] for p in peaks
                    if p - pre >= 0 and p + post < target.shape[2]]
            if not segs:
                continue
            by_class.setdefault(int(labels[i]), []).append(np.median(np.stack(segs), axis=0))
        self.templates_ = {k: np.median(np.stack(v), axis=0) for k, v in by_class.items()}
        if not self.templates_:
            raise ValueError("no usable beats to build class templates")
        self.fallback_ = np.median(np.stack(list(self.templates_.values())), axis=0)
        return self

    def predict(self, lead1: np.ndarray, labels: np.ndarray | None = None,
                peaks_per_record: Sequence[np.ndarray] | None = None) -> np.ndarray:
        x = np.asarray(lead1, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        n, T = x.shape
        out = np.zeros((n, len(self.lead_names), T), dtype=float)
        labels = np.zeros(n, dtype=int) if labels is None else np.asarray(labels, dtype=int)
        if peaks_per_record is None:
            from ..morphology.features import detect_rpeaks
            peaks_per_record = [detect_rpeaks(x[i], self.fs, self.cfg) for i in range(n)]
        W = self.templates_[next(iter(self.templates_))].shape[1]
        for i in range(n):
            tpl = self.templates_.get(int(labels[i]), self.fallback_)
            assert tpl.shape[1] == W
            for p in peaks_per_record[i]:
                lo, hi = p - self.offset_, p - self.offset_ + W
                a, b = max(0, lo), min(T, hi)
                if b <= a:
                    continue
                out[i, :, a:b] = tpl[:, a - lo : b - lo]
        return out


# --------------------------------------------------------------------------
# torch generators
# --------------------------------------------------------------------------
def _torch():
    import torch
    import torch.nn as nn

    return torch, nn


def build_unet(n_in: int = 1, n_out: int = 7, width: int = 32, depth: int = 3):
    """1-D U-Net. ``depth`` levels, no batch norm at depth 3 (matches V4 fold 9)."""
    torch, nn = _torch()

    class Down(nn.Module):
        def __init__(self, cin, cout, k=9, s=2):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(cin, cout, k, stride=s, padding=k // 2),
                nn.GroupNorm(4, cout),
                nn.GELU(),
                nn.Conv1d(cout, cout, k, padding=k // 2),
                nn.GELU(),
            )

        def forward(self, x):
            return self.net(x)

    class Up(nn.Module):
        def __init__(self, cin, cout, k=9):
            super().__init__()
            self.up = nn.ConvTranspose1d(cin, cout, 4, stride=2, padding=1)
            self.net = nn.Sequential(
                nn.Conv1d(cout * 2, cout, k, padding=k // 2),
                nn.GroupNorm(4, cout),
                nn.GELU(),
                nn.Conv1d(cout, cout, k, padding=k // 2),
                nn.GELU(),
            )

        def forward(self, x, skip):
            y = self.up(x)
            d = skip.shape[-1] - y.shape[-1]
            if d > 0:
                y = nn.functional.pad(y, (0, d))
            elif d < 0:
                skip = skip[..., : y.shape[-1]]
            return self.net(torch.cat([y, skip], dim=1))

    class UNet1D(nn.Module):
        def __init__(self):
            super().__init__()
            chans = [width * (2 ** i) for i in range(depth + 1)]
            self.inc = nn.Conv1d(n_in, chans[0], 9, padding=4)
            self.downs = nn.ModuleList([Down(chans[i], chans[i + 1]) for i in range(depth)])
            self.ups = nn.ModuleList([Up(chans[i + 1], chans[i]) for i in reversed(range(depth))])
            self.out = nn.Conv1d(chans[0], n_out, 1)

        def forward(self, x):
            skips = []
            y = self.inc(x)
            for d in self.downs:
                skips.append(y)
                y = d(y)
            for u, s in zip(self.ups, reversed(skips)):
                y = u(y, s)
            return self.out(y)

    return UNet1D()


def build_resnet(n_in: int = 1, n_out: int = 7, width: int = 64, blocks: int = 6):
    """Residual 1-D generator (dilated, so the receptive field covers a beat)."""
    torch, nn = _torch()

    class Block(nn.Module):
        def __init__(self, c, dilation):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation),
                nn.GELU(),
                nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation),
            )

        def forward(self, x):
            return x + self.net(x)

    class ResNet1D(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(n_in, width, 9, padding=4)
            self.blocks = nn.Sequential(*[Block(width, 2 ** (i % 3)) for i in range(blocks)])
            self.out = nn.Conv1d(width, n_out, 1)

        def forward(self, x):
            return self.out(self.blocks(self.inp(x)))

    return ResNet1D()


GENERATOR_NAMES = ("ridge", "template", "unet", "resnet")


def build_generator(name: str, cfg):
    if name == "ridge":
        return RidgeGenerator(alpha=float(cfg.get("models.generator.ridge.alpha")),
                              radius=int(cfg.get("models.generator.ridge.radius")))
    if name == "template":
        return TemplateGenerator(cfg=cfg, fs=float(cfg.get("sampling.analysis_hz")))
    if name == "unet":
        return build_unet(width=int(cfg.get("models.generator.unet.width")),
                          depth=int(cfg.get("models.generator.unet.depth")))
    if name == "resnet":
        return build_resnet(width=int(cfg.get("models.generator.resnet.width")),
                            blocks=int(cfg.get("models.generator.resnet.blocks")))
    raise KeyError(f"unknown generator '{name}'; have {GENERATOR_NAMES}")
