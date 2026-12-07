"""Detectors and evaluators.

Two families, named honestly (fixes C6):

*architecture-aligned evaluator*  a 1-D ResNet classifier from the same family as
the detector inside the auxiliary loss, retrained with different width and seed.
A gain here means "the loss made this family's verdict change", nothing more.

*independent evaluator*  a different family entirely: a patch Transformer, and a
gradient-boosted tree on the morphology features measured by
``morphology.features``. A gain here would be worth claiming; V4 claimed it
without having one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


def build_resnet_classifier(n_leads: int = 8, n_out: int = 1, width: int = 48,
                            blocks: int = 6, dropout: float = 0.0):
    """1-D ResNet classifier used both as ``D_aux`` and as the aligned evaluator."""
    import torch
    import torch.nn as nn

    class Block(nn.Module):
        def __init__(self, c, dilation):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation),
                nn.BatchNorm1d(c),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation),
            )

        def forward(self, x):
            return x + self.net(x)

    class ResNetClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Conv1d(n_leads, width, 9, padding=4),
                                     nn.BatchNorm1d(width), nn.GELU())
            self.blocks = nn.Sequential(*[Block(width, 2 ** (i % 3)) for i in range(blocks)])
            self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                      nn.Linear(width, n_out))

        def forward(self, x):
            return self.head(self.blocks(self.inp(x)))

    return ResNetClassifier()


def build_patch_transformer(n_leads: int = 8, n_out: int = 1, patch: int = 25,
                            dim: int = 64, depth: int = 3, heads: int = 4):
    """Patch Transformer: a genuinely different inductive bias from a CNN."""
    import torch
    import torch.nn as nn

    class PatchTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch = patch
            self.embed = nn.Conv1d(n_leads, dim, patch, stride=patch)
            layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads,
                                               dim_feedforward=dim * 2,
                                               batch_first=True, dropout=0.1)
            self.enc = nn.TransformerEncoder(layer, num_layers=depth)
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_out))

        def forward(self, x):
            if x.shape[-1] % self.patch:
                pad = self.patch - x.shape[-1] % self.patch
                x = nn.functional.pad(x, (0, pad))
            tokens = self.embed(x).transpose(1, 2)
            return self.head(self.enc(tokens).mean(dim=1))

    return PatchTransformer()


@dataclass
class MorphologyClassifier:
    """Gradient-boosted trees on the canonical morphology features.

    Features come from ``morphology.features`` -- the same 8-lead ST/T/QRS
    measurements the physiology analysis uses -- so this evaluator cannot be
    accused of sharing a blind spot with the CNN.
    """

    cfg: object = None
    max_iter: int = 200
    learning_rate: float = 0.06
    max_depth: int | None = None
    min_samples_leaf: int = 20

    FEATURES = ("st_j", "st60", "t_amp", "qrs_amp", "r_amp", "baseline", "qrs_duration_ms")

    def design(self, results) -> np.ndarray:
        cols = []
        for name in self.FEATURES:
            v = getattr(results, name, None)
            if v is None:
                continue
            v = np.asarray(v, dtype=float)
            if v.ndim == 1:
                v = v[:, None]
            cols.append(v)
        X = np.concatenate(cols, axis=1)
        if not np.isfinite(X).all():
            raise ValueError(
                "morphology features contain NaN; drop or flag those records explicitly "
                "instead of letting the tree impute them"
            )
        return X

    def fit(self, results, y: Sequence[int]) -> "MorphologyClassifier":
        from sklearn.ensemble import HistGradientBoostingClassifier

        self.model_ = HistGradientBoostingClassifier(
            max_iter=self.max_iter, learning_rate=self.learning_rate,
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
            random_state=0,
        ).fit(self.design(results), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, results) -> np.ndarray:
        p = self.model_.predict_proba(self.design(results))
        return p[:, 1] if p.shape[1] > 1 else p[:, 0]


@dataclass
class MeasuredLeadClassifier:
    """Same architecture, fed 1, 2 or 8 measured leads (the honest comparison)."""

    n_out: int = 1
    width: int = 48
    blocks: int = 6

    def build(self, n_leads: int):
        self.n_leads = n_leads
        return build_resnet_classifier(n_leads=n_leads, n_out=self.n_out,
                                       width=self.width, blocks=self.blocks)


EVALUATOR_FAMILIES = ("aligned_resnet", "patch_transformer", "morph_hgb")


def build_evaluator(family: str, n_leads: int, cfg):
    if family == "aligned_resnet":
        return build_resnet_classifier(
            n_leads=n_leads, width=int(cfg.get("models.evaluator.aligned.width")),
            blocks=int(cfg.get("models.evaluator.aligned.blocks")))
    if family == "patch_transformer":
        return build_patch_transformer(n_leads=n_leads,
                                       dim=int(cfg.get("models.evaluator.transformer.dim")))
    if family == "morph_hgb":
        return MorphologyClassifier(cfg=cfg)
    raise KeyError(f"unknown evaluator family '{family}'; have {EVALUATOR_FAMILIES}")
