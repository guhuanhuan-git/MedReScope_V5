"""Calibrate certificates on Fold 8 arrays and write certificate.csv.

Expects ``interim/calibration_fold8.npz`` with ``p_hat``, ``truth``, ``assessable``.
Exits 2 when the file is absent. This script does not open ``data/locked``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medrescope.config import Config  # noqa: E402
from medrescope.eval.summary import write_table  # noqa: E402
from medrescope.morphology.interpretation import STATEMENTS  # noqa: E402
from medrescope.runlog import write_run_note  # noqa: E402
from medrescope.stats.conformal import (  # noqa: E402
    apply_certificate,
    calibrate_certificate,
    certificate_report,
)


def main() -> int:
    cfg = Config.load(ROOT / "configs" / "base.yaml")
    path = cfg.path("paths.interim") / "calibration_fold8.npz"
    if not path.is_file():
        print(f"missing {path}", file=sys.stderr)
        return 2
    z = np.load(path, allow_pickle=False)
    cal = calibrate_certificate(
        z["p_hat"], z["truth"], z["assessable"],
        alpha=float(cfg.get("certify.alpha")),
        alpha_prime=float(cfg.get("certify.alpha_prime")),
        t_hi_grid=cfg.get("certify.t_hi_grid"),
        t_lo_grid=cfg.get("certify.t_lo_grid"),
    )
    calls = apply_certificate(z["p_hat"], cal["t_hi"], cal["t_lo"])
    report = certificate_report(calls, z["truth"], z["assessable"])
    out = ROOT / "results" / "summary"
    write_run_note(out, cfg)
    row = {
        "cohort": "fold8_calibration",
        "statement": "all",
        "alpha": float(cfg.get("certify.alpha")),
        "t_hi": cal["t_hi"] if cal["t_hi"] is not None else float("nan"),
        "t_lo": cal["t_lo"] if cal["t_lo"] is not None else float("nan"),
        "present_controlled": cal["present_controlled"],
        "absent_controlled": cal["absent_controlled"],
        **report,
    }
    write_table(pd.DataFrame([row]), out / "certificate.csv")
    names = list(STATEMENTS)
    if z["p_hat"].ndim == 2 and z["p_hat"].shape[1] == len(names):
        per = []
        for i, name in enumerate(names):
            one = certificate_report(calls[:, i], z["truth"][:, i], z["assessable"][:, i])
            per.append({"cohort": "fold8_calibration", "statement": name,
                        "alpha": float(cfg.get("certify.alpha")),
                        "t_hi": row["t_hi"], "t_lo": row["t_lo"], **one})
        write_table(pd.DataFrame(per), out / "certificate_by_statement.csv")
    print(out / "certificate.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
