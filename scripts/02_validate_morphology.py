"""Stage C validation of the morphology ruler on synthetic signals.

Produces results/morphology_validation/synthetic_validation.csv with bias, MAE
and worst-case error for known ST offsets, T amplitudes and QRS widths, plus a
noise-floor table. This is item 1 of analysis plan §6.4; items 2-4 (PTB-XL+
agreement, real-signal MDD, PhysOK threshold derivation) require the waveforms
and run in 03_validate_real.py after Stage A.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from medrescope.config import Config  # noqa: E402
from medrescope.morphology.features import measure_morphology  # noqa: E402
from medrescope.run import RunContext  # noqa: E402
from synth import synth_leads  # noqa: E402


def measure(x, cfg, fs=100.0):
    names = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
    return measure_morphology(x[None, ...], fs, names, cfg)


def main() -> int:
    cfg = Config.load(ROOT / "configs" / "base.yaml")
    ctx = RunContext.start(ROOT / "results" / "morphology_validation", "synthetic", cfg=cfg,
                           require_clean_git=False)
    rows = []

    for st in [-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]:
        x, truth = synth_leads(st_mv=st, t_mv=0.25, noise_mv=0.004, seed=11)
        res = measure(x, cfg)
        for lead in ("II", "V2", "V5"):
            li = res.lead_names.index(lead)
            est = float(res.st60[0, li])
            rows.append({
                "panel": "st_level", "condition": f"st={st:+.2f}mV", "lead": lead,
                "truth": st, "estimate": est, "error": est - st,
                "abs_error": abs(est - st),
                "valid": bool(res.beat_valid[0] and res.delineation_ok[0]),
            })

    for t in [-0.35, -0.15, 0.15, 0.35]:
        x, _ = synth_leads(st_mv=0.0, t_mv=t, noise_mv=0.004, seed=12)
        res = measure(x, cfg)
        for lead in ("II", "V2", "V5"):
            li = res.lead_names.index(lead)
            est = float(res.t_amp[0, li])
            rows.append({
                "panel": "t_amplitude", "condition": f"t={t:+.2f}mV", "lead": lead,
                "truth": t, "estimate": est, "error": est - t, "abs_error": abs(est - t),
                "valid": bool(res.beat_valid[0] and res.delineation_ok[0]),
            })

    for sigma in [10.0, 12.0, 16.0, 22.0, 26.0]:
        x, _ = synth_leads(qrs_mv=0.8, qrs_sigma_ms=sigma, st_mv=0.0, t_mv=0.2,
                          noise_mv=0.004, seed=13)
        res = measure(x, cfg)
        rows.append({
            "panel": "qrs_duration", "condition": f"sigma={sigma:.0f}ms", "lead": "II",
            "truth": np.nan, "estimate": float(res.qrs_duration_ms[0]), "error": np.nan,
            "abs_error": np.nan, "valid": bool(res.delineation_ok[0]),
        })

    # sensitivity of the measurement to additive noise (real-signal MDD needs waveforms)
    for noise in [0.0, 0.01, 0.02, 0.05]:
        ests = []
        for rep in range(5):
            x, _ = synth_leads(st_mv=0.10, t_mv=0.30, noise_mv=noise, seed=100 + rep)
            res = measure(x, cfg)
            ests.append(float(res.st60[0, 1]))
        ests = np.asarray(ests)
        rows.append({
            "panel": "noise_sensitivity", "condition": f"noise={noise:.2f}mV", "lead": "II",
            "truth": 0.10, "estimate": float(np.mean(ests)), "error": float(np.mean(ests) - 0.10),
            "abs_error": float(np.mean(np.abs(ests - 0.10))),
            "sd_across_realisations": float(np.std(ests, ddof=1)),
            "valid": True,
        })

    df = pd.DataFrame(rows)
    out = ctx.path / "synthetic_validation.csv"
    df.to_csv(out, index=False)
    ctx.add_output(out)

    summary = (
        df[df.panel.isin(["st_level", "t_amplitude", "noise_sensitivity"])]
        .groupby("panel")["abs_error"]
        .agg(["mean", "max", "count"])
        .reset_index()
    )
    s_out = ctx.path / "synthetic_summary.csv"
    summary.to_csv(s_out, index=False)
    ctx.add_output(s_out)

    report = [
        "# Synthetic morphology validation (Stage C, item 1)",
        "",
        f"Run: `{ctx.run_id}`  ",
        f"Records: {len(df)}  ",
        "",
        "| panel | mean absolute error | max absolute error | n |",
        "|---|---|---|---|",
    ]
    for _, r in summary.iterrows():
        unit = "ms" if r["panel"] == "qrs_duration" else "mV"
        report.append(f"| {r['panel']} | {r['mean']:.4f} {unit} | {r['max']:.4f} {unit} | {int(r['count'])} |")
    report += [
        "",
        "QRS duration across synthetic widths (sigma 10-26 ms):",
        "",
        "| condition | measured (ms) |",
        "|---|---|",
    ]
    for _, r in df[df.panel == "qrs_duration"].iterrows():
        report.append(f"| {r['condition']} | {r['estimate']:.1f} |")
    (ctx.path / "SYNTHETIC_VALIDATION_REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    ctx.add_output(ctx.path / "SYNTHETIC_VALIDATION_REPORT.md")

    print(df.groupby("panel")["abs_error"].describe())
    path = ctx.finish()
    print(f"manifest: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
