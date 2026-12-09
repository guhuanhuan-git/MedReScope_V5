"""Figures read ``results/summary`` and nothing else.

A missing table or a missing column is an error. Result values are not written
in this file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_table(summary_dir: Path, name: str, columns: list[str]) -> pd.DataFrame:
    path = Path(summary_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"figure source missing: {path}")
    df = pd.read_csv(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{name} is missing columns {missing}")
    return df


def _save(fig, out: Path, stem: str, table: pd.DataFrame) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=400)
    table.to_csv(out / f"{stem}_source.csv", index=False)
    plt.close(fig)


def figure_diagnosis(summary_dir: Path, out: Path) -> None:
    df = load_table(summary_dir, "diagnosis.csv",
                    ["cohort", "method", "task", "auroc", "sensitivity"])
    fig, ax = plt.subplots(figsize=(8, 4))
    for cohort, sub in df.groupby("cohort"):
        ax.plot(sub["method"], sub["auroc"], marker="o", linestyle="none", label=str(cohort))
    ax.set_ylabel("AUROC")
    ax.tick_params(axis="x", rotation=60)
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, out, "figure_diagnosis", df)


def figure_safety(summary_dir: Path, out: Path) -> None:
    df = load_table(summary_dir, "safety.csv", ["lambda", "statement", "fabricated", "masked"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for statement, sub in df.groupby("statement"):
        ax.plot(sub["lambda"], sub["fabricated"], marker="o", label=str(statement))
    ax.set_xlabel("diagnostic-loss weight")
    ax.set_ylabel("fabricated-statement rate")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, out, "figure_safety", df)


def figure_certificate(summary_dir: Path, out: Path) -> None:
    df = load_table(summary_dir, "certificate.csv",
                    ["statement", "coverage", "unconditional_false_present", "alpha"])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(df["coverage"], df["unconditional_false_present"])
    for _, row in df.iterrows():
        ax.annotate(str(row["statement"]), (row["coverage"], row["unconditional_false_present"]),
                    fontsize=7)
    if df["alpha"].nunique() == 1:
        ax.axhline(float(df["alpha"].iloc[0]), color="0.4", linewidth=0.8)
    ax.set_xlabel("coverage")
    ax.set_ylabel("patient-level false-present loss")
    fig.tight_layout()
    _save(fig, out, "figure_certificate", df)


def figure_triage(summary_dir: Path, out: Path) -> None:
    df = load_table(summary_dir, "triage.csv", ["policy", "add_rate", "miss_rate", "beta"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for policy, sub in df.groupby("policy"):
        ax.plot(sub["add_rate"], sub["miss_rate"], marker="o", label=str(policy))
    if df["beta"].nunique() == 1:
        ax.axhline(float(df["beta"].iloc[0]), color="0.4", linewidth=0.8)
    ax.set_xlabel("proportion asked for another lead")
    ax.set_ylabel("missed-referral rate")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, out, "figure_triage", df)


def figure_robustness(summary_dir: Path, out: Path) -> None:
    df = load_table(summary_dir, "robustness.csv", ["condition", "metric", "value"])
    fig, ax = plt.subplots(figsize=(7, 4))
    for metric, sub in df.groupby("metric"):
        ax.plot(sub["condition"], sub["value"], marker="o", label=str(metric))
    ax.tick_params(axis="x", rotation=60)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, out, "figure_robustness", df)


FIGURES = {
    "diagnosis": figure_diagnosis,
    "safety": figure_safety,
    "certificate": figure_certificate,
    "triage": figure_triage,
    "robustness": figure_robustness,
}


def render_all(summary_dir: Path, out: Path) -> tuple[list[str], list[str]]:
    written, errors = [], []
    for name, fn in FIGURES.items():
        try:
            fn(summary_dir, out)
            written.append(name)
        except (FileNotFoundError, KeyError) as exc:
            errors.append(f"{name}: {exc}")
    return written, errors
