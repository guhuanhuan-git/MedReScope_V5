"""Cache 500 Hz median beats and 100 Hz arrays for PTB-XL Folds 1-9.

Exits 2 when the PTB-XL archive is absent. Refuses immediately with PermissionError
if the locked test fold (Fold 10) is requested or if an output directory is under
a ``locked`` path. Never reads ``data/locked`` or ``strat_fold == 10``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medrescope.config import Config  # noqa: E402
from medrescope.io.cache_beats import (  # noqa: E402
    _worker_ptbxl_task,
    atomic_copy,
    extract_superclass_matrix,
    process_ptbxl_record,
)
from medrescope.runlog import write_run_note  # noqa: E402


def _has_locked(path: Path | None) -> bool:
    return path is not None and "locked" in {part.lower() for part in path.parts}


def _fold_filenames(fold: int) -> tuple[str, str, str]:
    return (
        f"beats_500hz_fold{fold}.npz",
        f"arrays_ptbxl_fold{fold}.npz",
        f"QC_FLOW_fold{fold}.csv",
    )


def _fold_complete(out_dir: Path, fold: int) -> bool:
    return all((out_dir / name).is_file() for name in _fold_filenames(fold))


def _sync_fold_files(out_dir: Path, copy_to: Path | None, fold: int) -> None:
    if copy_to is None:
        return
    for name in _fold_filenames(fold):
        src = out_dir / name
        dst = copy_to / name
        if src.is_file() and (not dst.is_file() or dst.stat().st_size != src.stat().st_size):
            atomic_copy(src, dst)


def _write_reconciled_qc(out_dir: Path, copy_to: Path | None) -> None:
    flow_files = sorted(out_dir.glob("QC_FLOW_fold*.csv"))
    if not flow_files:
        return
    combined = pd.concat([pd.read_csv(p, dtype={"primary_reason": str, "all_reasons": str})
                          for p in flow_files], ignore_index=True)
    combined["primary_reason"] = combined["primary_reason"].fillna("")
    combined["all_reasons"] = combined["all_reasons"].fillna("")
    combined = combined.sort_values(["fold", "record_id"]).reset_index(drop=True)
    qc_all = out_dir / "QC_FLOW.csv"
    combined.to_csv(qc_all, index=False)

    reasons = sorted({r for r in combined["primary_reason"].unique() if r})
    summary_rows = []
    for fold_val, sub in combined.groupby("fold", sort=True):
        row = {
            "fold": str(int(fold_val)),
            "n_input": int(len(sub)),
            "n_passed": int(sub["passed"].sum()),
            "n_excluded": int((~sub["passed"]).sum()),
        }
        for r in reasons:
            row[f"reason_{r}"] = int(((~sub["passed"]) & (sub["primary_reason"] == r)).sum())
        summary_rows.append(row)
    total = {
        "fold": "ALL_DEV",
        "n_input": int(len(combined)),
        "n_passed": int(combined["passed"].sum()),
        "n_excluded": int((~combined["passed"]).sum()),
    }
    for r in reasons:
        total[f"reason_{r}"] = int(((~combined["passed"]) & (combined["primary_reason"] == r)).sum())
    summary_rows.append(total)
    summary_path = out_dir / "QC_FLOW_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)

    if copy_to is not None:
        atomic_copy(qc_all, copy_to / "QC_FLOW.csv")
        atomic_copy(summary_path, copy_to / "QC_FLOW_summary.csv")


def run_cache(
    cfg: Config,
    folds: Sequence[int],
    out_dir: Path,
    copy_to: Path | None = None,
    workers: int = 1,
    limit: int = 0,
    resume: bool = False,
) -> int:
    test_fold = int(cfg.get("splits.ptbxl.test_fold"))
    if any(int(f) == test_fold for f in folds):
        raise PermissionError(f"Fold {test_fold} is locked and must not be cached by development script")
    if _has_locked(out_dir) or _has_locked(copy_to):
        raise PermissionError(f"refusing to write a development cache under locked path: {out_dir} / {copy_to}")

    root = cfg.path("paths.ptbxl")
    meta_path = root / "ptbxl_database.csv"
    scp_path = root / "scp_statements.csv"
    if not meta_path.is_file() or not scp_path.is_file():
        print(f"missing {meta_path} or {scp_path}. Download PTB-XL v1.0.3 records500 first.", file=sys.stderr)
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    write_run_note(out_dir, cfg)

    table = pd.read_csv(meta_path)
    # Lock safety: strip Fold 10 immediately and never touch it.
    table = table[table["strat_fold"] != test_fold].copy()

    superclasses = list(cfg.get("labels.superclasses"))
    leads8 = list(cfg.get("leads.independent"))
    stmt_fs = float(cfg.get("sampling.statement_hz"))

    for fold in folds:
        fold = int(fold)
        if resume and _fold_complete(out_dir, fold):
            print(f"[fold {fold}] already cached, resuming/syncing", flush=True)
            _sync_fold_files(out_dir, copy_to, fold)
            continue

        sub = table[table["strat_fold"] == fold].sort_values("ecg_id").reset_index(drop=True)
        if limit and len(sub) > limit:
            sub = sub.iloc[:limit].copy()
        if sub.empty:
            print(f"[fold {fold}] no records found", file=sys.stderr)
            return 2

        y_mat = extract_superclass_matrix(sub, scp_path, superclasses)
        tasks = [
            (
                int(row.ecg_id),
                int(row.patient_id),
                str(row.filename_hr),
                getattr(row, "age", np.nan),
                getattr(row, "sex", np.nan),
                getattr(row, "pacemaker", None),
                bool(getattr(row, "validated_by_human", False)),
                y_mat[i],
                root,
                cfg,
            )
            for i, row in enumerate(sub.itertuples(index=False))
        ]

        t0 = time.perf_counter()
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                outcomes = list(pool.map(_worker_ptbxl_task, tasks, chunksize=16))
        else:
            outcomes = [
                process_ptbxl_record(*t[:10])  # exact signature
                for t in tasks
            ]
        dt = time.perf_counter() - t0

        kept = [o for o in outcomes if o.passed]
        if not kept:
            raise RuntimeError(f"fold {fold}: every record failed QC or beat detection")

        qc_rows = [
            {
                "fold": fold,
                "record_id": o.ecg_id,
                "patient_id": o.patient_id,
                "passed": bool(o.passed),
                "primary_reason": o.primary_reason,
                "all_reasons": o.all_reasons,
            }
            for o in outcomes
        ]
        assert len(qc_rows) == len(kept) + sum(1 for o in outcomes if not o.passed)

        twelve_names = list(kept[0].twelve_names or ())
        beats_arr = np.stack([o.beat_500hz for o in kept]).astype(np.float32)
        x100_arr = np.stack([o.x_100hz for o in kept]).astype(np.float32)
        y_arr = np.stack([o.y for o in kept]).astype(np.int8)
        rec_ids = np.asarray([o.ecg_id for o in kept], dtype=np.int64)
        pat_ids = np.asarray([o.patient_id for o in kept], dtype=np.int64)
        ages = np.asarray([o.age for o in kept], dtype=np.float32)
        sexes = np.asarray([o.sex for o in kept], dtype=np.int8)
        val_human = np.asarray([o.validated_by_human for o in kept], dtype=bool)

        beats_name, arrays_name, qc_name = _fold_filenames(fold)
        np.savez_compressed(
            out_dir / beats_name,
            median_beats=beats_arr,
            record_ids=rec_ids,
            patient_ids=pat_ids,
            age=ages,
            sex=sexes,
            y=y_arr,
            validated_by_human=val_human,
            lead_names=json.dumps(twelve_names),
            fs=np.array([stmt_fs], dtype=np.float32),
        )
        np.savez_compressed(
            out_dir / arrays_name,
            x=x100_arr,
            y=y_arr,
            record_ids=rec_ids,
            patient_ids=pat_ids,
            age=ages,
            sex=sexes,
            validated_by_human=val_human,
            channel_names=json.dumps(leads8),
        )
        pd.DataFrame(qc_rows).to_csv(out_dir / qc_name, index=False)
        _sync_fold_files(out_dir, copy_to, fold)

        rate = len(outcomes) / max(dt, 1e-6)
        print(
            f"[fold {fold}] in={len(outcomes)} kept={len(kept)} excluded={len(outcomes) - len(kept)} "
            f"elapsed={dt:.2f}s ({rate:.2f} rec/s)",
            flush=True,
        )

    _write_reconciled_qc(out_dir, copy_to)
    return 0


def parse_args(argv: List[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cache PTB-XL Folds 1-9 (500 Hz median beats + 100 Hz arrays)")
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7, 8, 9])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--copy-to", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "base.yaml")
    return ap.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = Config.load(args.config)
    out_dir = args.out_dir if args.out_dir is not None else cfg.path("paths.interim")
    return run_cache(
        cfg=cfg,
        folds=args.folds,
        out_dir=out_dir,
        copy_to=args.copy_to,
        workers=args.workers,
        limit=args.limit,
        resume=args.resume,
    )


if __name__ == "__main__":
    raise SystemExit(main())
