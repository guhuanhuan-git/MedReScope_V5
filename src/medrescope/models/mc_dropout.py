"""MC-dropout scores. The threshold on top of them is the ordinary Fold-8 rule.

This is the empirical-uncertainty baseline. It is not a conformal guarantee:
the spread across stochastic passes is reported, and any cutoff applied to it
is labelled as empirical.
"""

from __future__ import annotations

def mc_dropout_scores(model, batch, n_passes: int):
    """Mean and standard deviation of ``n_passes`` stochastic forwards."""
    import torch

    if n_passes < 2:
        raise ValueError("MC dropout needs at least two passes")
    was_training = model.training
    model.train(True)
    draws = []
    with torch.no_grad():
        for _ in range(n_passes):
            draws.append(model(batch))
    model.train(was_training)
    stacked = torch.stack(draws, dim=0)
    return stacked.mean(dim=0), stacked.std(dim=0, unbiased=False)
