"""Cache 500 Hz median beats for folds 1–9. Exits 2 when the archive is absent.

Fold 10 is not read. ``data/locked`` is not read.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from medrescope.config import Config  # noqa: E402
from medrescope.io.cache_beats import cache_beats  # noqa: E402
from medrescope.io.readers import read_wfdb_mv  # noqa: E402
from medrescope.runlog import write_run_note  # noqa: E402

KEEP = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]


def _records(table: pd.DataFrame, root: Path):
    for row in table.itertuples(index=False):
        sig, fs, names, _ = read_wfdb_mv(root / row.filename_hr)
        missing = [lead for lead in KEEP if lead not in names]
        if missing:
            yield int(row.ecg_id), None, "missing:" + ",".join(missing)
            continue
        ordered = sig[[names.index(lead) for lead in KEEP]]
        yield int(row.ecg_id), ordered, float(fs)


def main() -> int:
    cfg = Config.load(ROOT / "configs" / "base.yaml")
    root = cfg.path("paths.ptbxl")
    meta = root / "ptbxl_database.csv"
    if not meta.is_file():
        print(f"missing {meta}. Download PTB-XL v1.0.3 records500 first.", file=sys.stderr)
        return 2
    out = cfg.path("paths.interim") / "beats_500hz"
    if "locked" in {part.lower() for part in out.parts}:
        print(f"refusing to cache into {out}", file=sys.stderr)
        return 2
    write_run_note(out, cfg)
    table = pd.read_csv(meta)
    dev = table[table["strat_fold"] != int(cfg.get("splits.ptbxl.test_fold"))]
    path = cache_beats(_records(dev, root), KEEP, cfg, out)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
