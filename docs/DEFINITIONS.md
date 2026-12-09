# Definitions

One definition per concept, implemented once, called by every cohort. If a
definition is not in this file it does not exist, and if the code disagrees with
this file the code is wrong.

## Sampling and preprocessing

Both cohorts are 500 Hz natively and are decimated to 100 Hz with
`scipy.signal.resample_poly(x, 1, 5)` (Kaiser-windowed anti-aliasing FIR, β = 5.0).
No cohort gets a different filter chain. V4 averaged five samples with a boxcar on
the Chinese cohort and used the published 100 Hz PTB-XL release for the other,
so the two cohorts were not measured by the same instrument (M3).

Chain: unit verification (µV → mV by explicit division, never by assuming a
scale) → 0.5 Hz 2nd-order Butterworth zero-phase high-pass → 50 Hz notch (Q = 30,
both archives are from 50 Hz mains regions) → single decimation.

## R peaks and the median beat

R peaks are detected on the **real** Lead I, with the method configured in
`morphology.rpeak.method`. Candidate peak sets from both polarities and from the
built-in derivative-energy detector are scored on RR-interval plausibility, and
the most plausible wins. `abs(lead I)` is never used as the detection signal:
that is how V4 locked onto S waves and T waves (M1/M3).

Beats whose window does not fit, or whose RR deviates by more than
`qc.rr_outlier_fraction` from the median RR on either side, are dropped. A
record with fewer than `qc.min_valid_beats` usable beats is invalid, not
zero-filled (M2).

The median beat is the sample-wise median across the accepted beats, window
`morphology.median_beat_ms` around the R peak.

## Fiducials

QRS onset, J point (QRS offset) and T end are delineated on the **real** median
beat, on the lead with the largest QRS deflection, and those instants are reused
unchanged for the generated waveform. The measurement therefore asks "is the
voltage at the same instant recovered?", not "does the generated trace contain a QRS
somewhere". This is the design that makes the comparison patient-specific rather
than morphological-in-the-abstract, and it is stated explicitly in the Methods.

Delineation is derivative-threshold based (fraction of the maximum |d/dt| within
±150 ms of R, with a sustain requirement), with NeuroKit2 DWT available as an
alternative. Each beat carries `delineation_ok`; failures are counted and reported,
never silently imputed.

## Baseline

The isoelectric level is the PQ junction: mean voltage in
`[QRS_onset − 40 ms, QRS_onset − 10 ms]`. If that window is unavailable, the PR
segment is used (`pr_segment_pad_ms`). The V4 "TP baseline" window R−250 to
R−150 ms sits in the P/PR region at normal heart rates and is not a TP segment at
all (M1).

Every lead gets its own baseline, measured on its own signal. Comparing a
generated lead against a real lead uses each signal's own baseline, so a global
DC offset cannot be mistaken for a morphology error.

## ST level

ST is the mean voltage in a 20 ms window centred on the offset sample, minus the
baseline. The primary offset is **J + 60 ms**; J + 40 ms is reported for heart
rates above 100 bpm and as a sensitivity analysis. V4 used a fixed R + 60 ms with
no J point, which lands inside the QRS in wide complexes and evaluates the wrong
instant throughout (M1).

## T wave

Signed extreme amplitude within `[J + 80 ms, T_end]` relative to baseline.
Polarity is −1/0/+1 with a flat deadband of 0.05 mV; a lead is **not comparable**
if either side is flat, and is excluded from the concordance denominator rather
than counted as a mismatch. Noise-driven polarity flips near zero are thereby not
scored as physiological failure.

## QRS

Peak-to-peak amplitude from QRS onset to J point — the actual QRS, so wide
complexes are not truncated by a ±50 ms window (M1). Ratio uses the median across
precordial leads, and leads whose real amplitude is below `metrics.qrs_min_amp_mv`
are excluded from the denominator. A near-zero denominator cannot produce a ratio
of 120 (M2).

## Physiological preservation (PhysOK)

Defined in `metrics.physiology.physok`, with parameters in `configs/base.yaml`
under `physok`. A record is preserved when:

1. mean ST error across the pre-specified leads ≤ `st_tolerance_mv`;
2. T-polarity concordance over comparable leads ≥ `t_concordance_min`;
3. precordial QRS ratio within `[qrs_ratio_min, qrs_ratio_max]`.

Unmeasurable components make the record `valid = False`; invalid records are
reported in a separate denominator and are never counted as preserved or failed.
The strict and lenient bands exist only as sensitivity analyses. The primary
tolerance is `max(MDD p95, 0.05 mV)`, derived from the half-split analysis
(`results/morphology_validation/real_fold8/`), and the whole definition is frozen
in the analysis plan before Fold 10 is unlocked.

## Four states

A = diagnostic correct and preserved; B = correct and not preserved (the
dissociation state); C = incorrect and preserved; D = incorrect and not
preserved. Every rate is reported as numerator/denominator over four denominators:
all records, diagnostically correct records, true positives, and detected true
positives. The evaluator and the threshold that define "correct" are named in the
table footnote, because a four-state table without that attribution is a number
without a meaning.

## Thresholds

Target specificity 0.90, threshold = 90th percentile of negative scores
(`thresholds.operating.quantile_threshold`). Non-domain-adapted detectors freeze
the threshold on **generated** Fold 8 — the input domain they will be evaluated
on — never on real signals; V4's 90% on real signals became 80.9–84.4% on
generated ones, which handed the models sensitivity they had not earned (N2).
Domain-adapted detectors train on Fold 8a and freeze the threshold on Fold 8b.
The achieved specificity is always recomputed and reported; the string `0.9000`
must never appear as an output.

## Units of analysis

PTB-XL: patient-level, earliest `ecg_id` per `patient_id` within a fold.
China: patient-level, one record per patient per the PhysioNet description, with
the wording quoted in the Methods and the absence of a longitudinal identifier
stated as a caveat (`docs/DATA_PROVENANCE.md` §2.1).

## Minimum detectable difference (MDD)

For each real record, accepted beats are split into two interleaved halves, each
half yields a median beat, and both are measured with `measure_median_beats` —
the same code that measures real-versus-generated pairs. The 95th percentile of
the per-record disagreement is the measurement noise floor. An effect below the
MDD is reported as "not distinguishable from measurement noise" regardless of its
p-value (M6).

## Clinical statements

Read only by `morphology.interpretation.interpret`, only from a median beat at
≥250 Hz (the configured rate is 500 Hz; watch recordings may be 250 Hz). Limb
leads III, aVR, aVL and aVF are recomputed from I and II before measurement.

A statement is true, false, or unmeasured. Unmeasured is not absence.

* ST elevation: J-point elevation in two contiguous leads. 0.1 mV outside V2–V3.
  In V2–V3: 0.25 mV for men under 40, 0.20 mV for men 40 or older, 0.15 mV for
  women. Missing age or sex uses 0.25 mV, so a missing demographic cannot create
  the call.
* ST depression: J-point depression of at least 0.05 mV that is not upsloping
  (`ST at J+60 − ST at J` ≤ 0), in two contiguous leads.
* T-wave inversion: deeper than 0.1 mV in a lead with R/S > 1, two contiguous leads.
* Pathological Q: in V2–V3, any Q of at least 20 ms or a QS complex; elsewhere, a
  Q of at least 30 ms and at least 0.1 mV deep. Two contiguous leads.
* Wide QRS: QRS duration at least 120 ms.
* Left ventricular hypertrophy: Sokolow–Lyon, SV1 + max(RV5, RV6) ≥ 3.5 mV.
* Poor R-wave progression: R in V3 ≤ 0.3 mV. This one is a research-operational
  rule; the Universal Definition does not give it.

Contiguous pairs are inferior (II–III, III–aVF, II–aVF), lateral (I–aVL, V5–V6)
and anteroseptal (V1–V2, V2–V3, V3–V4). aVR is measured and never used as a
territorial lead.

`discordance` is the only comparison between a real statement and a generated
one: fabricated (absent then present), masked (present then absent), concordant,
or unassessable.

## Effect size language

"Not clinically perceptible" requires the 95% CI to lie inside ±MDD and below the
smallest guideline-relevant increment. For ST that increment is 0.05 mV — and it
is a *research operational* threshold, not the Fourth Universal Definition's
diagnostic threshold. The Definition's 0.5 mm applies to new horizontal or
downsloping ST **depression**; diagnostic ST **elevation** is 1 mm in most leads
and 1.5–2.5 mm in V2–V3 depending on age and sex (W5).
