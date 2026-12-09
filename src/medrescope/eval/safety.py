"""False statements against the real 12-lead, and the dose-response test.

Rates use :func:`statement_error_rates`. The trend test is the one Jonckheere
implementation in ``stats.paired``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ..morphology.interpretation import STATEMENTS, statement_error_rates
from ..stats.paired import jonckheere_terpstra


def safety_table(real_present: np.ndarray, generated_present: np.ndarray,
                 assessable: np.ndarray, lam: float, seed: int,
                 statement_names: Sequence[str] = STATEMENTS) -> pd.DataFrame:
    """One row per statement. Arrays are (patients, statements), aligned with names."""
    real_present = np.asarray(real_present, dtype=bool)
    generated_present = np.asarray(generated_present, dtype=bool)
    assessable = np.asarray(assessable, dtype=bool)
    if real_present.shape[-1] != len(statement_names):
        raise ValueError("statement axis does not match statement_names")
    rows = []
    for i, name in enumerate(statement_names):
        rates = statement_error_rates(
            real_present[..., i], generated_present[..., i], assessable[..., i]
        )
        rows.append({"lambda": float(lam), "seed": int(seed), "statement": name, **rates})
    return pd.DataFrame(rows)


def dose_response(table: pd.DataFrame, statement: str, column: str = "fabricated",
                  n_perm: int = 1000, seed: int = 0) -> dict:
    """Jonckheere trend of one rate across λ, using each seed as a replicate."""
    sub = table[table["statement"] == statement]
    lambdas = sorted(sub["lambda"].unique())
    groups = [sub.loc[sub["lambda"] == lam, column].to_numpy(dtype=float) for lam in lambdas]
    result = jonckheere_terpstra(groups, n_perm=n_perm, alternative="increasing",
                                 rng=np.random.default_rng(seed))
    result["statement"] = statement
    result["column"] = column
    result["lambdas"] = lambdas
    return result
