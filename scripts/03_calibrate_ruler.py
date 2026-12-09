"""Stage C / Stage 1: Calibrate the 500 Hz 7-statement clinical ruler on patient-deduplicated Fold 8.

Measures:
  1. Continuous 500 Hz half-split MDD + 7-statement half-split agreement/kappa.
  2. Bland-Altman & correlation vs unit-verified PTB-XL+ (12SL and Uni-G) features.
  3. 7-statement Cohen's kappa vs GE 12SL statement acronyms and 12SL feature thresholds.

Reads strictly ``strat_fold == splits.ptbxl.val_fold`` (Fold 8). Never reads Fold 10
or ``data/locked``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medrescope.config import Config  # noqa: E402
from medrescope.io.cache_beats import atomic_copy  # noqa: E402
from medrescope.morphology.calibrate import (  # noqa: E402
    calibrate_one_record,
    compute_12sl_kappa,
    compute_ptbxl_plus_bland_altman,
    summarise_statement_half_split,
)
from medrescope.morphology.mdd import summarise  # noqa: E402
from medrescope.runlog import write_run_note  # noqa: E402
from medrescope.splits.ptbxl import patient_level  # noqa: E402


def _has_locked(path: Path | None) -> bool:
    return path is not None and "locked" in {part.lower() for part in path.parts}


def _write_report(
    out_dir: Path,
    rec_df: pd.DataFrame,
    mdd_df: pd.DataFrame,
    stmt_df: pd.DataFrame,
    ba_df: pd.DataFrame,
    k_df: pd.DataFrame,
) -> Path:
    lines = [
        "# Fold 8 500 Hz 7-Statement Ruler Calibration Report",
        "",
        f"* Patient-deduplicated Fold 8 records: {len(rec_df)}",
        f"* QC passed: {int(rec_df['qc_passed'].sum())}",
        f"* Full-record beat & delineation valid: {int(rec_df['full_delineation_ok'].sum())}",
        f"* Half-split valid: {int(rec_df['half_ok'].sum())}",
        "",
        "## 1. Continuous 500 Hz Half-Split MDD",
        "",
        mdd_df.to_string(index=False),
        "",
        "## 2. 7-Statement Half-Split Agreement & Kappa (500 Hz)",
        "",
        stmt_df.to_string(index=False),
        "",
        "## 3. PTB-XL+ Pooled & Global Bland-Altman",
        "",
    ]
    if not ba_df.empty:
        pooled = ba_df[ba_df["lead"].isin(["Global", "Global_med", "POOLED_12"])]
        lines.append(pooled.to_string(index=False))
    else:
        lines.append("* PTB-XL+ feature files not present.")
    lines += [
        "",
        "## 4. 7-Statement vs GE 12SL Kappa",
        "",
        k_df.to_string(index=False) if not k_df.empty else "* PTB-XL+ 12SL files not present.",
    ]
    report_path = out_dir / "RULER_CALIBRATION_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_calibration(
    cfg: Config,
    out_dir: Path,
    copy_to: Path | None = None,
    limit: int = 0,
    seed: int = 20261207,
    workers: int = 2,
) -> int:
    if _has_locked(out_dir) or _has_locked(copy_to):
        raise PermissionError(f"refusing to write calibration under locked path: {out_dir} / {copy_to}")

    ptbxl_dir = cfg.path("paths.ptbxl")
    meta_path = ptbxl_dir / "ptbxl_database.csv"
    if not meta_path.is_file():
        print(f"missing {meta_path}. Stage PTB-XL 500 Hz first.", file=sys.stderr)
        return 2

    val_fold = int(cfg.get("splits.ptbxl.val_fold"))
    test_fold = int(cfg.get("splits.ptbxl.test_fold"))
    if val_fold == test_fold:
        raise PermissionError("val_fold must not equal test_fold")

    meta = pd.read_csv(meta_path)
    sub = meta[meta["strat_fold"] == val_fold].copy()
    sub = patient_level(sub, rule="earliest")
    if limit and len(sub) > limit:
        sub = sub.iloc[:limit].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    write_run_note(out_dir, cfg)

    tasks = [
        (
            int(row.ecg_id),
            int(row.patient_id),
            str(row.filename_hr),
            getattr(row, "age", None),
            getattr(row, "sex", None),
            getattr(row, "pacemaker", None),
            bool(getattr(row, "validated_by_human", False)),
            ptbxl_dir,
            cfg,
            seed,
        )
        for row in sub.itertuples(index=False)
    ]

    t0 = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(calibrate_one_record, tasks, chunksize=16))
    else:
        pairs = [calibrate_one_record(t) for t in tasks]
    dt = time.perf_counter() - t0

    rec_rows = [p[0] for p in pairs]
    half_results = [p[1] for p in pairs]
    rec_df = pd.DataFrame(rec_rows)

    mdd_summary = summarise(half_results)
    mdd_df = pd.DataFrame([
        {"metric": k, "value": v}
        for k, v in mdd_summary.items()
        if not isinstance(v, dict)
    ])
    stmt_df = summarise_statement_half_split(rec_df)

    plus_dir = cfg.path("paths.ptbxl_plus")
    ba_df = compute_ptbxl_plus_bland_altman(rec_df, plus_dir)
    k_df, mapping = compute_12sl_kappa(rec_df, plus_dir)

    files = []
    p_rec = out_dir / "fold8_500hz_records.csv"
    rec_df.to_csv(p_rec, index=False)
    files.append(p_rec)

    p_mdd = out_dir / "fold8_500hz_mdd_summary.csv"
    mdd_df.to_csv(p_mdd, index=False)
    files.append(p_mdd)

    p_stmt = out_dir / "fold8_7stmt_halfsplit.csv"
    stmt_df.to_csv(p_stmt, index=False)
    files.append(p_stmt)

    p_ba = out_dir / "fold8_ptbxl_plus_bland_altman.csv"
    ba_df.to_csv(p_ba, index=False)
    files.append(p_ba)

    p_map = out_dir / "12sl_statement_mapping.json"
    p_map.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    files.append(p_map)

    p_k = out_dir / "fold8_12sl_kappa.csv"
    k_df.to_csv(p_k, index=False)
    files.append(p_k)

    p_rep = _write_report(out_dir, rec_df, mdd_df, stmt_df, ba_df, k_df)
    files.append(p_rep)

    if copy_to is not None:
        for f in files:
            atomic_copy(f, copy_to / f.name)
        note = out_dir / "RUN_NOTE.json"
        if note.is_file():
            atomic_copy(note, copy_to / "RUN_NOTE.json")

    rate = len(rec_df) / max(dt, 1e-6)
    print(
        f"[calibrate_ruler] fold={val_fold} n={len(rec_df)} qc_ok={int(rec_df['qc_passed'].sum())} "
        f"delin_ok={int(rec_df['full_delineation_ok'].sum())} half_ok={int(rec_df['half_ok'].sum())} "
        f"elapsed={dt:.2f}s ({rate:.2f} rec/s)",
        flush=True,
    )
    return 0


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Calibrate 500 Hz 7-statement clinical ruler on Fold 8")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = Config.load(args.config)
    out_dir = args.out_dir if args.out_dir is not None else cfg.path("paths.results") / "ruler_calibration"
    return run_calibration(
        cfg=cfg,
        out_dir=out_dir,
        copy_to=args.copy_to,
        limit=args.limit,
        seed=args.seed,
        workers=args.workers,
    )


if __name__ == "__main__":
    raise SystemExit(main())
