"""Safety-experiment grid: the λ values and seeds named in the analysis plan."""

from __future__ import annotations

from ..train.engine import UnitSpec


def safety_units(cfg) -> list[UnitSpec]:
    seeds = [int(s) for s in cfg.get("certify.seeds")]
    lambdas = [float(v) for v in cfg.get("certify.lambda_grid")]
    units = []
    for seed in seeds:
        units.append(UnitSpec(arch="resnet1d", objective="bce", lam=0.0, seed=seed,
                              role="detector"))
        for lam in lambdas:
            units.append(UnitSpec(
                arch="unet", objective="l1", lam=lam, seed=seed, role="generator",
                detector_seed=None if lam == 0.0 else seed,
            ))
    return units
