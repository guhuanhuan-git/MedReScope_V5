# MedReScope V5 — Certify or Measure

The paper under this tree is *Certify or measure: when smartwatch ECGs can rely
on AI and when an additional lead must be recorded*. The earlier audit-centred
rebuild (physiological fidelity under a diagnostic loss) is retained as the
safety result, not the main claim. The execution spec is
`MedReScope_V5_改造提示词.md` on the desktop (2026-12-07); it replaces the
previous prompt.

Held-out caches (PTB-XL Fold 10, the Chinese 30,152, SJLIFE) belong in
`data/locked/`. Development scripts do not read that directory. The freeze is
the git commit of the short analysis plan, written before the first test-set
run. There is no code-level lock.

V4 is **not** the starting point for results. V4 is the starting point for
*hypotheses*: see `docs/AUDIT_V4_VERIFICATION.md` for the line-by-line audit that
motivates the rebuild (four defects independently sufficient to force a rewrite of
the abstract).

## Status

| Stage | Content | State |
|---|---|---|
| A | data acquisition, checksums, provenance | **blocked** — needs the 500 Hz archives (see below); provenance and citation checks done |
| B | unified preprocessing + QC | implemented (`preprocess/signal.py`), tested |
| C | morphology ruler + validation | implemented; synthetic validation done; real-signal MDD ready to run (`scripts/03_validate_real.py`) |
| D | splits + analysis plan | patient-level folds are implemented; the code lock is gone; `analysis_plan/ANALYSIS_PLAN_CERTIFY.md` is a **draft**, committed before the first test-set run |
| E | generators + objectives + λ grid | implemented for `ridge`, `template`, `unet`, `resnet`; four reconstruction objectives; λ grid; unit resume |
| F | evaluators (aligned vs independent) | aligned ResNet, patch Transformer and morphology-tree evaluators implemented; measured-lead comparison via `MeasuredLeadClassifier` |
| G–I | thresholds, metrics, statistics | implemented and tested |
| J | mechanism analysis | supplementary only; the primary safety result is the statement fabrication table |
| K | locked cohorts | not read by development scripts; caches belong in `data/locked` |
| L | sensitivity analyses | watch transfer and asynchronous leads are implemented; they run when recordings exist |
| M–P | figures, number check, manuscript | figures and the decimal check read `results/summary` only; the manuscript is written after the numbers exist |

Tests: `python -m pytest tests -q`.

## Scripts

| script | when it does something |
|---|---|
| `02_validate_morphology.py` | synthetic ruler check, no archive |
| `03_validate_real.py` | real-signal MDD; exits if PTB-XL is absent |
| `04_train_units.py --smoke` | wiring check on synthetic waveforms |
| `05_cache_beats.py` | 500 Hz median-beat cache; exits if the archive is absent; does not read `data/locked` |
| `06_summarise.py` | `results/summary/diagnosis.csv` from `interim/predictions` |
| `07_certify.py` | Fold 8 certificate thresholds from `interim/calibration_fold8.npz` |
| `08_figures.py` | figures from `results/summary` only |
| `09_check_numbers.py MANUSCRIPT.md` | every decimal in the manuscript must occur in a summary CSV |

External input formats are in `docs/MODEL_CONTRACTS.md`. ECGFounder and BeatDiff
are not reimplemented. A missing checkpoint or a missing BeatDiff clone is an
error, not a guessed network.

```bash
python scripts/04_train_units.py --smoke
```

This trains a detector, an `L1` generator, an `L1 + λ·BCE` generator that consumes
the frozen detector, and a patch-Transformer evaluator on synthetic waveforms, and
writes `results/smoke_synthetic/` with checkpoints, histories, float16 predictions
and `DONE.json` markers. **It is a plumbing check, not a result** — the directory
says so in `SMOKE_README.md`, and no number from it may be quoted.

With real data, the same script enumerates the full grid (architectures ×
objectives × λ × seeds), skips completed units, and requires the interim cache:

```
interim/arrays_ptbxl_fold1_7.npz, arrays_ptbxl_fold8.npz
  x (n, 8, 1000) float32 mV | y (n, 5) int8 | record_ids | patient_ids
  channel_names (json) | morph_weights (n, T) optional, for morph_weighted
```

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
  config.py                typed access; ${paths.x} references resolved recursively
  run.py                   manifest writer (git sha, config hash, versions, outputs)
  preprocess/signal.py     one filter chain for both cohorts; QC flags
  morphology/features.py   THE morphology implementation (R peaks, J point, ST/T/QRS)
  morphology/mdd.py        half-split measurement noise floor
  metrics/physiology.py    ST/T/QRS error, PhysOK, four-state with denominators
  metrics/agreement.py     Bland-Altman and error-on-truth regression
  stats/paired.py          cluster/hierarchical bootstrap, Wilcoxon, Holm, Wilson, McNemar, JT
  stats/auc.py             DeLong, cluster bootstrap of AUC differences
  thresholds/operating.py  quantile rule; achieved specificity is always measured
  splits/ptbxl.py          patient-level folds, 8a/8b, and the Fold-10 unlock guard
  models/generators.py     ridge, class-template, UNet1D, ResNet1D
  models/detectors.py      D_aux / aligned evaluator, patch Transformer, morphology tree
  objectives/losses.py     L1, L2, Huber, morphology-weighted, auxiliary BCE term
  train/engine.py          determinism, early stopping, resume markers, prediction dumps
  mechanism/template.py    beat-aligned imprinting test with null and positive control
  registry.py              manuscript number provenance
tests/                     94 tests, including synthetic ECGs with known truth
docs/                      audit, data provenance, definitions
analysis_plan/             frozen plan (draft until approved)
scripts/                   02 morphology validation, 03 MDD, 04 training units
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
