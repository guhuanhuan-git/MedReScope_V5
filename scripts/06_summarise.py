"""Write results/summary tables from arrays already on disk.

Looks for ``interim/predictions/*.npz`` with keys ``y``, ``scores``, ``method``,
``task``, ``cohort``. Exits 2 when that directory is empty. Does not read
``data/locked``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medrescope.config import Config  # noqa: E402
from medrescope.eval.summary import diagnosis_row, gap_from_aucs, threshold_on_fold8, write_table  # noqa: E402
from medrescope.runlog import write_run_note  # noqa: E402


def main() -> int:
    cfg = Config.load(ROOT / "configs" / "base.yaml")
    src = cfg.path("paths.interim") / "predictions"
    files = sorted(src.glob("*.npz")) if src.is_dir() else []
    if not files:
        print(f"no prediction arrays in {src}", file=sys.stderr)
        return 2
    out = ROOT / "results" / "summary"
    write_run_note(out, cfg)
    rows = []
    fold8 = {}
    for path in files:
        z = np.load(path, allow_pickle=False)
        key = (str(z["method"]), str(z["task"]))
        if str(z["cohort"]) == "fold8":
            fold8[key] = (z["y"], z["scores"])
    target = float(cfg.get("thresholds.target_specificity"))
    for path in files:
        z = np.load(path, allow_pickle=False)
        key = (str(z["method"]), str(z["task"]))
        if key not in fold8:
            print(f"no Fold 8 scores for {key}; threshold not invented", file=sys.stderr)
            return 2
        threshold = threshold_on_fold8(fold8[key][0], fold8[key][1], target)
        rows.append(diagnosis_row(str(z["cohort"]), str(z["method"]), str(z["task"]),
                                  z["y"], z["scores"], threshold))
    table = pd.DataFrame(rows)
    write_table(table, out / "diagnosis.csv")
    # Measurement gap uses the named rows when all three exist.
    gap_rows = []
    for (cohort, task), sub in table.groupby(["cohort", "task"]):
        by = {row.method: row.auroc for row in sub.itertuples()}
        if {"I+II", "best_single", "all"}.issubset(by):
            for method, auc in by.items():
                gap_rows.append(gap_from_aucs(cohort, task, method, auc, by["best_single"],
                                              by["all"], by["I+II"]))
    if gap_rows:
        write_table(pd.DataFrame(gap_rows), out / "gap.csv")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
