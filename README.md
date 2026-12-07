# MedReScope V5

Re-analysis pipeline for *"Diagnostic optimisation can compromise physiological
fidelity in AI-generated electrocardiograms"*, rebuilt so that every number,
figure and claim is produced by code from a frozen analysis plan.

V4 is **not** the starting point for results. V4 is the starting point for
*hypotheses*: see `docs/AUDIT_V4_VERIFICATION.md` for the line-by-line audit that
motivates the rebuild (four defects independently sufficient to force a rewrite of
the abstract).

## Status

| Stage | Content | State |
|---|---|---|
| A | data acquisition, checksums, provenance | **blocked** — needs the 500 Hz archives (see below) |
| B | unified preprocessing + QC | implemented (`preprocess/signal.py`), tested |
| C | morphology ruler + validation | implemented (`morphology/features.py`); synthetic validation done; real-signal MDD pending data |
| D | splits + frozen analysis plan | splits implemented; `analysis_plan/ANALYSIS_PLAN_V5.md` is a **DRAFT awaiting human approval** |
| E | generators + objectives + λ grid | not started (needs data) |
| F | evaluators (aligned vs independent) | not started |
| G–I | thresholds, metrics, statistics | implemented (`thresholds/`, `metrics/`, `stats/`), tested |
| J | mechanism analysis with positive control | not started |
| K | one-shot unlock of Fold 10 + external | **blocked by design** on the frozen plan |
| L | sensitivity analyses | not started |
| M–P | figures, number registry, manuscript, package | registry implemented; the rest not started |

Tests: `python -m pytest tests -q` → 53 passing.

## Install

```bash
python -m pip install -r requirements.lock.txt
```

`wfdb` and `neurokit2` are required. `torch` is required only from Stage E onwards.

## Run

```bash
# Stage B/C validation (no waveform data needed)
python scripts/02_validate_morphology.py

# tests
python -m pytest tests -q
```

Every script writes `results/<stage>/<run_id>/manifest.json`. A result without a
manifest does not exist.

## Data

Raw waveforms are not distributed with this repository. Both archives must be
downloaded from PhysioNet at 500 Hz:

* PTB-XL v1.0.3 — `records500/`, `ptbxl_database.csv`, `scp_statements.csv`
* Chinese 12-lead archive v1.0.0 — WFDB records and `ConditionNames_SNOMED-CT.csv`

Cite them as recorded in `docs/DATA_PROVENANCE.md`. Set the location once:

```bash
export MEDRESCOPE_DATA_ROOT=/path/to/data     # or edit configs/base.yaml
```

No path is hardcoded anywhere in `src/`; only `configs/base.yaml` names locations,
and only through `MEDRESCOPE_DATA_ROOT`.

## Layout

```
configs/base.yaml          every path, seed, tolerance and definition
src/medrescope/
  config.py                typed access; paths resolved against the repo root
  run.py                   manifest writer (git sha, config hash, versions, outputs)
  preprocess/signal.py     one filter chain for both cohorts; QC flags
  morphology/features.py   THE morphology implementation (R peaks, J point, ST/T/QRS)
  metrics/physiology.py    ST/T/QRS error, PhysOK, four-state with denominators
  metrics/agreement.py     Bland-Altman and error-on-truth regression
  stats/paired.py          cluster/hierarchical bootstrap, Wilcoxon, Holm, Wilson, McNemar, JT
  stats/auc.py             DeLong, cluster bootstrap of AUC differences
  thresholds/operating.py  quantile rule; achieved specificity is always measured
  registry.py              manuscript number provenance
tests/                     53 tests, including synthetic ECGs with known truth
docs/                      audit, data provenance, definitions
analysis_plan/             frozen plan (draft until approved)
results/                   per-run outputs, each with a manifest
```

## Non-negotiable rules encoded in the code

1. No result constant in a figure script or a manuscript. Numbers come from
   `results/` through `registry.py`; `registry.unverified_numbers()` fails the
   build on any literal it cannot source.
2. No manual edits to files under `results/`.
3. Fold 10 and the Chinese lock are read once, after `v5-plan-frozen`.
4. Thresholds, hyperparameters and model selection never touch an evaluation fold.
5. One definition per concept: PhysOK, four states, ST/T/QRS measurement and the
   threshold rule each exist exactly once.
6. Missing data are flagged, never filled. `preprocess_record` raises on NaN.

## Determinism note

MPS (Apple) and CUDA (NVIDIA) do not guarantee bitwise-identical reductions. The
manifest records the device; one representative training unit is run on CPU and on
the available accelerator and the metric delta is reported in the README of the
results directory, as required by the analysis plan. This checkout was created on
Windows with CUDA available, not on the M5 target machine — see
`docs/AUDIT_V4_VERIFICATION.md` for why the platform difference matters for the
500 Hz sensitivity analysis in particular.
