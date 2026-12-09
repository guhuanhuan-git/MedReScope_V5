# ANALYSIS PLAN — MedReScope V5

**STATUS: SUPERSEDED as the study plan (2026-12-07).**

The confirmatory questions are now H1 measurement gap, H2 false-statement rate
versus λ, and H3 certification coverage on Fold 10. The short replacement plan
is written at stage 4 of the Certify-or-Measure spec, after the Fold 9
checkpoint, and committed before any test-set run. The decisions below that are
still in force: epoch selection by Fold 8 reconstruction loss, and the λ
fallback rule.

**STATUS OF THIS FILE: draft of the previous plan. Not frozen.**

This file must not be tagged `v5-plan-frozen` and no code may read Fold 10 or the
Chinese lock until (a) every `OPEN` item below is resolved, (b) the MDD values are
filled in, and (c) a human has approved this document. The commit hash of the
approved version goes into the supplement.

Drafted 2026-12-07. Owner: study statistician + first author. Approver: ______.

---

## 1. Hypotheses

**H1 (alignment).** Adding a diagnostic auxiliary loss to a Lead-I→7-lead
generator improves the metrics of the detector used *inside that loss* and of
detectors from the same architecture family, by more than the measurement
resolution. Directional, one-sided.

**H2 (fidelity).** The same auxiliary loss increases patient-specific
morphological error (ST at J+60, T polarity discordance, precordial QRS ratio) and
reduces physiological preservation, with a monotone dose–response in λ.

**H3 (utility).** The diagnostic utility of the generated leads does not exceed
direct classification from the measured Lead I on any independent evaluator, and
is strictly lower than adding one physically measured lead (I+II, I+V2).

H1 is deliberately written as an *alignment* hypothesis rather than "the model gets
better", because V4's own data show the gain does not survive an evaluator from a
different family (`docs/AUDIT_V4_VERIFICATION.md`, C6).

## 2. Primary endpoints (few, pre-specified, Fold 10 only)

Both are **patient-level, paired (Aux λ* − L1)** on PTB-XL Fold 10, patient = unit,
earliest `ecg_id` retained:

| # | endpoint | statistic |
|---|---|---|
| P1 | ST-segment absolute error, mean over the 6 precordial + II leads, measured at J+60 ms | paired mean difference, hierarchical bootstrap 95% CI, Wilcoxon |
| P2 | Physiological preservation rate (PhysOK, single definition §4.1) | paired difference in proportions, McNemar + Wilson CI |

λ* is fixed in §6 before any Fold 10 label is read. No other endpoint is
confirmatory.

## 3. Secondary and exploratory

Secondary (reported, multiplicity-controlled inside family F2):
S1 inferior ST error (II/III/aVF); S2 precordial QRS ratio; S3 T-polarity
concordance; S4 MI sensitivity at the achieved specificity; S5 MI AUROC on the
architecture-aligned evaluator.

Exploratory (no confirmatory claim): independent-evaluator AUROC; four-state
composition; dose–response over the λ grid; regression-to-the-mean slopes;
mechanism analyses; external-cohort diagnostic metrics; wearable-condition
simulations.

## 4. Definitions (each exists once, in code)

### 4.1 Physiological preservation (PhysOK)
Computed by `metrics.physiology.physok` from `configs/base.yaml:physok`.

* ST error ≤ `st_tolerance_mv` where the value is `max(MDD95, 0.05 mV)` — **OPEN**:
  MDD95 measured on real Fold 8 split halves (`03_validate_real.py`).
* T polarity concordance ≥ 0.70 over leads where **both** T waves exceed the
  0.05 mV flat deadband; leads with a flat T on either side are excluded, not
  counted as mismatches.
* Precordial QRS amplitude ratio ∈ [0.70, 1.40], computed as the median over
  V1–V6 of gen/real, using only leads whose real QRS ≥ 0.05 mV. **OPEN**: the
  bounds are provisional and must be justified against the MDD and the clinical
  literature before freezing.
* Records where a component is unmeasurable are `valid = False`, reported as a
  separate denominator, and never counted as preserved or as failed.

Strict and lenient bands exist **only** as sensitivity analyses.

### 4.2 Four-state decomposition
A = diagnostic correct ∧ preserved; B = correct ∧ not preserved; C = incorrect ∧
preserved; D = incorrect ∧ not preserved. Every rate is reported with numerator
and denominator over four denominators: all records, diagnostically correct,
true positives, detected true positives. The evaluator and threshold used to define
"correct" are named in the table footnote.

### 4.3 Threshold rule
`quantile_threshold`: 90th percentile of negative scores, i.e. target specificity
0.90.

* Non-DA detectors: frozen on **generated** Fold 8 (input domain identical to the
  evaluation domain), never on real signals. Rationale: N2 in the audit.
* DA detectors: trained on Fold 8a, threshold frozen on Fold 8b.
* The achieved specificity is always recomputed and reported; nothing prints 0.9000.

### 4.4 Unit of analysis
PTB-XL: patient-level, earliest `ecg_id` per `patient_id` within each fold. China:
patient-level, one record per patient (see `docs/DATA_PROVENANCE.md` §2.1), with the
inference and its caveat stated in the Methods. Record-level results are
supplementary.

## 5. Statistical methods

Fixed before analysis; implemented in `src/medrescope/stats/`.

* Paired continuous: mean and median difference, cluster bootstrap 95% CI (2,000
  resamples, patient = cluster), two-sided Wilcoxon signed-rank.
* Multi-seed: per-seed point estimates, mean ± SD across seeds; primary CI from the
  hierarchical bootstrap (seeds, then patients). Seeds are not treated as
  independent evidence.
* AUC difference: paired DeLong test plus cluster bootstrap CI.
* Sensitivity at fixed specificity: McNemar on discordant pairs + bootstrap CI.
* Proportions: Wilson CI; paired proportion differences by McNemar.
* Dose–response: Jonckheere–Terpstra across λ levels, and a mixed model with λ
  continuous and seed as a random effect.
* p-value floors: report `p < 1e-16`; never `p < 1e-300`. Effect sizes and CIs are
  the primary output.

**Multiplicity families (exhaustive list).**

* F1 (confirmatory, Holm): P1, P2 on Fold 10. m = 2.
* F2 (secondary, Holm within family): S1, S2, S3, S4, S5 on Fold 10. m = 5.
* F3 (external morphological, Holm): ST error and PhysOK on {China morph-positive,
  China assessed, China full}. m = 6.
* Everything else is exploratory and reported unadjusted, labelled as such.

## 6. Primary λ

**Rule approved 2026-12-07; value still OPEN.**

Selected from Fold 8/9 only, before any Fold 10 label is read, from the λ grid
`[0, 0.01, 0.03, 0.05, 0.12, 0.25, 0.5]`. Selection rule, applied mechanically:
choose the smallest λ whose MI-sensitivity gain over λ=0 exceeds the Fold 8/9 seed
SD **and** whose PhysOK loss is smallest among those candidates; if no λ satisfies
the first condition, the primary comparison becomes λ = 0.12 (the value V4 claimed)
and the paper reports that the pre-registered grid produced no qualifying dose.
The chosen λ, the fold-8/9 evidence and the rule application are recorded in
`results/lambda_selection/` and reported at checkpoint 4.

Two consequences of that fallback, fixed now so they cannot be decided later: the
abstract will not present λ = 0.12 as an optimised value, and the dose–response
figure is reported in full whether or not a dose qualifies.

## 6a. Model selection criterion

Every unit — regardless of objective or λ — selects its epoch by **Fold 8
validation reconstruction loss**, never by the total loss and never by a diagnostic
metric. Stopping on the total loss would let large-λ units be chosen for diagnostic
fit, so the λ comparison would confound "the loss changed the model" with "the
loss changed which epoch was kept". Sensitivity analysis: re-select epochs by total
loss for the primary λ and report whether the conclusion moves.

## 7. Pre-specified sensitivity analyses

1. 500 Hz analysis for P1/P2 (L1 vs λ*, 3 seeds).
2. Wearable simulation on the Lead-I input: 0.5–40 Hz band-pass; added baseline
   wander; EMG noise at several SNRs; ±20% amplitude scaling. No retraining.
3. QC relaxed: include records that failed QC.
4. PhysOK strict and lenient bands; continuous ST threshold curve 0.025–0.100 mV.
5. ST measured at J+40 ms instead of J+60 ms.
6. Patient de-duplication: earliest vs random `ecg_id`.
7. PTB-XL records with `validated_by_human == True` only.
8. Detector seeds: replace each generator seed's paired `D_aux` with a fixed
   external detector.

## 8. Interpretation rules (fixed in advance)

* An effect is called **not clinically perceptible** when its 95% CI lies entirely
  within ±MDD95 and below the smallest guideline-relevant increment (0.05 mV for
  ST, one lead for T polarity, 0.10 for the QRS ratio).
* H2 is supported only if the effect exceeds MDD95 **and** the dose–response test
  rejects at the Holm-adjusted level.
* H3 is supported if the upper bound of the CI for (generated − measured lead)
  AUC is below 0 for at least one measured-lead comparison and above 0 for none.
* If the independent evaluator shows no gain (H1 fails outside the aligned family),
  the title and abstract must say so; the planned alternative wording is: diagnostic
  supervision changes what the aligned detector reports without adding diagnostic
  information visible to an independent evaluator.

## 9. Analysis-history disclosure (for the supplement)

To be completed with dates and what was seen: V2/V3 iterations (PARO, ADRA, CARE
abandoned), the 14,999 Chinese records exposed before V4, the V4 λ inconsistency,
the V4 mechanism test, and every deviation after `v5-plan-frozen`. Each deviation
is listed with the reason and the before/after results.

---

### Open items blocking the freeze

1. MDD95 for ST error, T discordance and QRS ratio on real Fold 8 signals.
2. PhysOK numerical bounds derived from (1) plus clinical anchors.
3. λ* selected per §6.
4. Confirmatory endpoint wording reviewed by a statistician.
5. Author/affiliation/ethics block for the manuscript (human input).

## 10. Decision log

| date | decision | decided by | consequence |
|---|---|---|---|
| 2026-12-07 | Primary unit is patient-level PTB-XL Fold 10; Fold 9 is development only | study lead | main claims move off Fold 9 (W17) |
| 2026-12-07 | λ fallback rule in §6 accepted as written | study lead | a null dose–response is reported, not hidden |
| 2026-12-07 | Epoch selection by validation reconstruction loss for all units (§6a) | implemented, needs statistician sign-off | preserves comparability across λ |
| 2026-12-07 | No data acquisition performed in the build environment; Stage A deferred | study lead | MDD and PhysOK bounds remain unset, so no evaluation may run |
| 2026-12-07 | Development on Windows/CUDA; reproducibility check must also pass on the M5 target | study lead | manifests record the device; a CPU/MPS delta is reported |
