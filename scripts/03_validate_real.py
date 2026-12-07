"""Stage C, items 3-4: measurement noise floor (MDD) on real PTB-XL signals.

Reads Fold 8 records at 500 Hz, pushes them through the same preprocessing chain
as everything else, splits each record's beats into two halves, measures both and
reports how much the ruler disagrees with itself. The 95th percentile of that
disagreement is the number every effect size must be compared against, and it is
the lower bound of the PhysOK ST tolerance.

Usage
-----
    python scripts/03_validate_real.py --limit 400
    python scripts/03_validate_real.py --limit 400 --ptbxl-plus path/to/ptbxl_plus.csv

Exit code 2 means the raw data directory is missing; the message says what to
download. This script never fabricates or imputes a waveform.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from medrescope.config import Config  # noqa: E402
from medrescope.io.readers import read_wfdb_mv  # noqa: E402
from medrescope.morphology.mdd import half_split, summarise  # noqa: E402
from medrescope.preprocess.signal import preprocess_record, qc_record  # noqa: E402
from medrescope.run import RunContext  # noqa: E402


def _select_records(cfg, limit: int, seed: int) -> pd.DataFrame:
    ptbxl_dir = cfg.path("paths.ptbxl")
    meta_path = ptbxl_dir / "ptbxl_database.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"{meta_path} not found. Download PTB-XL v1.0.3 (records500/, "
            "ptbxl_database.csv, scp_statements.csv) into paths.ptbxl; see "
            "docs/DATA_PROVENANCE.md and README.md."
        )
    meta = pd.read_csv(meta_path)
    fold = int(cfg.get("splits.ptbxl.val_fold"))
    sub = meta[meta["strat_fold"] == fold].copy()
    # patient-level: keep the earliest record per patient, as in the main analysis
    sub = sub.sort_values(["patient_id", "ecg_id"]).drop_duplicates("patient_id", keep="first")
    if limit and len(sub) > limit:
        sub = sub.sample(n=limit, random_state=seed)
    return sub.sort_values("ecg_id").reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=400, help="records to measure (0 = all)")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--ptbxl-plus", type=Path, default=None,
                    help="optional PTB-XL+ feature CSV for external agreement (item 2)")
    args = ap.parse_args()

    cfg = Config.load(ROOT / "configs" / "base.yaml")
    ptbxl_dir = cfg.path("paths.ptbxl")
    try:
        records = _select_records(cfg, args.limit, args.seed)
    except FileNotFoundError as exc:
        print(f"[data missing] {exc}", file=sys.stderr)
        return 2

    leads = list(cfg.get("leads.independent"))
    ctx = RunContext.start(ROOT / "results" / "morphology_validation", "real_fold8", cfg=cfg,
                           require_clean_git=False)

    rows = []
    results = []
    t0 = time.perf_counter()
    L = len(leads)
    for k, rec in enumerate(records.itertuples(index=False)):
        path = ptbxl_dir / getattr(rec, "filename_hr")
        try:
            sig, fs, names, unit_src = read_wfdb_mv(path)
        except Exception as exc:  # noqa: BLE001 - reported, never silently dropped
            rows.append({"ecg_id": rec.ecg_id, "ok": False, "reason": f"read_error:{exc}"})
            results.append(_failed(f"read_error:{exc}", L))
            continue

        missing = [l for l in leads if l not in names]
        if missing:
            rows.append({"ecg_id": rec.ecg_id, "ok": False,
                         "reason": f"missing_leads:{','.join(missing)}"})
            results.append(_failed("missing_leads:" + ",".join(missing), L))
            continue
        idx = [names.index(l) for l in leads]
        x = sig[idx]

        qc = qc_record(x, fs, cfg, meta={"pacemaker": bool(getattr(rec, "pacemaker", False))})
        if not qc["passed"]:
            reason = "qc:" + ",".join(qc["reasons"])
            rows.append({"ecg_id": rec.ecg_id, "ok": False, "reason": reason})
            results.append(_failed(reason, L))
            continue

        x = preprocess_record(x, fs, cfg)
        r = half_split(x, float(cfg.get("sampling.analysis_hz")), leads, cfg,
                       seed=args.seed + int(rec.ecg_id))
        row = {
            "ecg_id": int(rec.ecg_id),
            "patient_id": getattr(rec, "patient_id", None),
            "unit_source": unit_src,
            "native_fs": fs,
            "ok": bool(r.ok),
            "reason": r.reason,
            "n_beats": r.n_beats,
            "st_abs_mean_mv": float(np.nanmean(r.st_abs_diff)) if r.ok else np.nan,
            "st_abs_lead_p95_mv": float(np.nanpercentile(r.st_abs_diff, 95)) if r.ok else np.nan,
            "t_discordance": float(np.nanmean(r.t_discordant)) if r.ok else np.nan,
            "qrs_ratio_dev": float(np.nanmedian(np.abs(r.qrs_ratio - 1.0))) if r.ok else np.nan,
            "jitter_ms": r.jitter_ms,
            "qrs_dur_ms": r.qrs_dur_ms,
        }
        rows.append(row)
        results.append(r)
        if k == 0:
            dt = time.perf_counter() - t0
            print(f"first record took {dt:.2f} s; projected total "
                  f"{dt * len(records) / 60:.1f} min for {len(records)} records")

    df = pd.DataFrame(rows)
    out_csv = ctx.path / "half_split.csv"
    df.to_csv(out_csv, index=False)
    ctx.add_output(out_csv)

    results = []
    for r in rows:
        if "st_abs_mean_mv" not in r:
            continue
        L = len(leads)
        results.append(_to_result(r, L))

    summary = summarise(results)
    sdf = pd.DataFrame([{"metric": k, "value": v} for k, v in summary.items()
                        if not isinstance(v, dict)])
    s_out = ctx.path / "mdd_summary.csv"
    sdf.to_csv(s_out, index=False)
    ctx.add_output(s_out)

    st_tol = max(float(summary.get("st_abs_mean_p95", np.nan)),
                 float(cfg.get("physok.st_tolerance_floor_mv", 0.05)))
    _write_report(ctx, df, summary, st_tol, args)

    if args.ptbxl_plus is not None:
        _agreement_with_ptbxl_plus(ctx, df, args.ptbxl_plus)

    print(sdf.to_string(index=False))
    print(f"\nPhysOK ST tolerance floor from MDD: {st_tol:.4f} mV")
    print(f"manifest: {ctx.finish()}")
    return 0


def _failed(reason: str, n_leads: int):
    from medrescope.morphology.mdd import HalfSplitResult

    return HalfSplitResult(False, reason, 0, np.full(n_leads, np.nan),
                           np.full(n_leads, np.nan), np.full(n_leads, np.nan),
                           np.nan, np.nan)


def _write_report(ctx, df, summary, st_tol, args) -> None:
    ok = df[df["ok"]]
    lines = [
        "# Real-signal measurement noise floor (Stage C, MDD)",
        "",
        f"Run: `{ctx.run_id}`  ",
        f"Records requested: {len(df)}; measured: {len(ok)}; failed: {len(df) - len(ok)}",
        "",
        "## Disagreement between two halves of the same record's beats",
        "",
        "| quantity | value |",
        "|---|---|",
    ]
    for key in ("st_abs_mean_median", "st_abs_mean_p90", "st_abs_mean_p95",
                "st_abs_lead_p95", "t_discordance_median", "t_discordance_p95_records",
                "qrs_ratio_dev_p50", "qrs_ratio_dev_p95", "jitter_ms_median",
                "jitter_ms_p95", "qrs_duration_median_ms", "n_beats_median"):
        if key in summary:
            v = summary[key]
            lines.append(f"| {key} | {v:.4f} |" if isinstance(v, float) else f"| {key} | {v} |")
    lines += [
        "",
        "## Derived thresholds (to be reviewed before the plan is frozen)",
        "",
        f"* PhysOK ST tolerance floor: `max(MDD p95, floor) = {st_tol:.4f} mV`.",
        "* T-polarity requirement: the concordance floor must be above the "
        "1 - p95 discordance rate, so noise alone cannot fail a record.",
        "* Precordial QRS ratio band: must contain `1 +/- qrs_ratio_dev_p95`.",
        "",
        "## Failures",
        "",
    ]
    reasons = summary.get("failure_reasons", {})
    if reasons:
        for k, v in sorted(reasons.items()):
            lines.append(f"* `{k}`: {v}")
    else:
        lines.append("* none")
    lines += [
        "",
        "## Caveat",
        "",
        "Half of a record's beats is a noisier median beat than the whole record, so "
        "this is a *conservative* (generous) estimate of measurement noise: differences "
        "below it are certainly not detectable. It is not a substitute for the "
        "synthetic known-truth tests, which bound systematic bias rather than variance.",
    ]
    (ctx.path / "MDD_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ctx.add_output(ctx.path / "MDD_REPORT.md")


def _agreement_with_ptbxl_plus(ctx, df, path: Path) -> None:
    """Bland-Altman of our ST estimate vs PTB-XL+ features, if that table exists."""
    try:
        ext = pd.read_csv(path)
    except Exception as exc:  # noqa: BLE001
        print(f"[ptbxl+] could not read {path}: {exc}", file=sys.stderr)
        return
    merged = df.merge(ext, on="ecg_id", how="inner", suffixes=("", "_ext"))
    cols = [c for c in merged.columns if "st" in c.lower() and c != "st_abs_mean_mv"]
    lines = [
        "# Agreement with PTB-XL+ features (Stage C, item 2)",
        "",
        f"Matched records: {len(merged)} of {len(df)}",
        "",
        "Candidate PTB-XL+ columns: " + ", ".join(cols[:20]),
        "",
        "Bland-Altman is computed only for the columns a reviewer confirms correspond "
        "to the same quantity; this file deliberately does not guess.",
    ]
    (ctx.path / "PTBXL_PLUS_AGREEMENT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    ctx.add_output(ctx.path / "PTBXL_PLUS_AGREEMENT.md")


if __name__ == "__main__":
    raise SystemExit(main())
