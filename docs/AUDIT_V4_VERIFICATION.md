# V4 audit — independent code verification

Scope: every defect listed in the V5 brief (C1–C6, M1–M6, W1–W18), checked line by
line against `MedReScope_NPJ_Digital_Medicine_Submission_FINAL/`. Each row states
what the code actually does, the evidence, and whether the V5 brief's description
was accurate. Newly discovered defects carry an `N` identifier.

Status legend: **CONFIRMED** (brief accurate), **CONFIRMED + WORSE** (defect
extends further than described), **PARTIAL** (mechanism differs), **NEW**.

---

## 1. Fatal issues

### C1 — two different models presented as one — **CONFIRMED + WORSE**

* `phase10b_dissociation.py:178-179`
  `elif obj == "Aux_Clf_plus_L1": loss = l1_loss(pred, bw) + 0.05 * BCEWithLogits(det_train_aux(...))`
  → λ = 0.05 for every number in Table 2, Fig. 2, Fig. 3, Fig. 4, Fig. 5 and every
  Fold 9 statistic.
* `phase10f_unseen_confirm.py:140-142` → λ = 0.12 for Fold 10 and China.
* `SOURCES/MANUSCRIPT_ENGLISH_NPJDM_FINAL.md:122` states λ = 0.12 for `Aux_Clf_plus_L1`
  without qualification.
* Worse: see **N1** — the Fold 9, Fold 10 and China generators are *three different
  architectures that share only their name*.

**V5 disposition:** one λ per comparison, taken from the config; the λ actually
used is written into the run manifest and the table footnote; the λ grid
`[0, 0.01, 0.03, 0.05, 0.12, 0.25, 0.5]` is a pre-registered dose–response
analysis (`configs/base.yaml:training.lambda_grid`), not a post-hoc choice.

### C2 — PhysOK defined three different ways — **CONFIRMED**

| location | ST (mV) | T concordance | QRS ratio |
|---|---|---|---|
| `phase10b_dissociation.py:215` | ≤ 0.050 | ≥ 0.75 | [0.70, 1.40] |
| `phase10f_unseen_confirm.py:235-236` | ≤ 0.050 | ≥ 0.70 | [0.65, 1.50] |
| `phase10d_physiocert.py:164-169` | Strict 0.035 / Standard 0.050 / Lenient 0.075 | 0.75 / 0.70 / 0.65 | [0.70,1.40] / [0.65,1.50] / [0.55,1.75] |

The manuscript (`:126`) describes the **10F** definition as "Standard" while
reporting the **10B** numbers (43.70% → 41.64%). Under 10B's definition the T
criterion is 0.75, so the reported values are neither the "Standard" band of 10D
nor the definition given in the Methods. Fold 9 (43.70/41.64, 10B) and Fold 10
(64.39/50.32, 10F) are therefore not comparable, yet are plotted side by side in
Fig. 6b and in one sentence at `:82`.

**V5 disposition:** one function, `metrics.physiology.physok`, parameterised only
by the config; it raises if the band is unset (`tests/test_metrics.py:81`); strict
and lenient bands exist solely as sensitivity analyses.

### C3 — headline statistics have no code path — **CONFIRMED**

* `FIGURES/plot_figures_final.py:110-112` and `REPRODUCIBILITY_PACKAGE/code/plot_figures_final.py:110-112`
  hardcode the Fold 9 effect and CI:
  `diffs_2 = [0.0011, 0.0073, -0.0219]`, `lo_2 = [0.0007, 0.0063, -0.0237]`,
  `hi_2 = [0.0015, 0.0083, -0.0199]`.
* Same file `:283-288` hardcodes `diffs = [0.0011] + ...` and `los`/`his`;
  `:291-292` hardcodes `ph_l1 = [55.51]`, `ph_ax = [53.40]`.
* `phase10f_unseen_confirm.py:29-32` evaluates `X_te = mm100[te_mask]` — all 2,198
  Fold 10 **records**, no patient de-duplication. The only test is
  `wilcoxon(st_err_aux, st_err_l1)` at `:302`, record level, with no CI, no
  clustering and no multiplicity control.
* `FINAL_MANUSCRIPT_NUMERICAL_AUDIT.csv` nonetheless reports Fold 10 as
  `PTBXL_Holdout_Fold10_PatientLevel`, n = 1,904, with bootstrap CIs, Wilcoxon p
  and `holm_bonferroni_p`. No script in the package writes this file (10F writes
  only `V4_EXTERNAL_UNSEEN_CONFIRMATION.csv`). The file was produced by code that
  is not in the submission.
* `FINAL_CLAIM_TO_SOURCE_TRACEABILITY.csv` columns are
  `value, description, source_artifact, present_in_en, present_in_cn, status`;
  `status = VERIFIED` means "the string occurs in both manuscripts", not "the
  value was recomputed".

**V5 disposition:** `stats/paired.py` (cluster bootstrap, hierarchical bootstrap,
Wilcoxon, Holm, Wilson, McNemar, Jonckheere–Terpstra) and `stats/auc.py` (DeLong,
cluster bootstrap of AUC differences); `registry.py` replaces string matching with
a value registry that renders manuscript placeholders and refuses unknown keys
(`tests/test_registry.py`).

### C4 — the "template imprinting" test is invalid by construction — **CONFIRMED**

* `phase10c_shortcut.py:358-361`:
  `pop_means_va[t_name] = np.mean(X_va[m, 1:, :], axis=0)` — a point-wise average
  of 10-s records with **no beat alignment**. Averaging unaligned beats cancels
  nearly the whole waveform, so the template is close to a flat line and any
  cosine similarity with it is ≈ 0 regardless of what the generator did.
* `:433-437` compares `delta_gen` to `template = pop_means_va[t] - pop_means_va["NORM"]`.
* The claim is repeated in the manuscript (`:67`, `:96`, `:166`), the cover letter
  (`:13`), the novelty statement and the supplementary (`:18`).

The reported value (`mean_cos_delta_vs_pop_path_template = 0.0006` for MI) is what
a near-flat reference vector *must* produce. It cannot falsify anything.

**V5 disposition:** beat-aligned templates, a permutation null distribution and —
decisively — a **positive control** in which a known pathology template is
injected at 10/25/50% of ‖Δ‖ and the test must detect it. The permitted wording is
"no evidence of template imprinting", never "falsified" (`analysis_plan` §13.1).

### C5 — DA thresholds set on the evaluation set — **CONFIRMED**

* `phase10c_shortcut.py:268-270`:
  `p_neg_c = p_c[y_c == 0, t_idx]; th_c = float(np.quantile(p_neg_c, 0.90))`
  where `p_c` is Fold 9 (`CALIBRATION`) — the evaluation set itself.
* `:280` writes `"actual_cal_spec": 0.9000` as a literal, so the hardcoded value
  also *defines* the reported specificity.
* `phase10e_correction.py:121-122` repeats it and says so in a comment:
  "freeze threshold at 90% spec on Fold 9 neg".
* `MANUSCRIPT_ENGLISH_NPJDM_FINAL.md:125` claims "Operating thresholds were frozen
  at 90% specificity on Fold 8."

**V5 disposition:** Fold 8 is split into patient-stratified 8a/8b; DA detectors
are trained on 8a and thresholded on 8b (`thresholds.operating.quantile_threshold`);
achieved specificity is always recomputed (`apply_threshold`) and never asserted.

### C6 — the "independent" evaluator shares the training detector's architecture — **CONFIRMED**

`phase10b_dissociation.py:99-121`: `Det8` is one class; `fit_det(42, 48)` is the
detector inside the loss, `fit_det(2026, 32)` is the "independent" evaluator. Same
stem, same residual blocks, same head — only width and seed differ.
`MANUSCRIPT_ENGLISH_NPJDM_FINAL.md:124` calls the latter an "independent evaluator".

**V5 disposition:** two explicitly named families. `architecture-aligned evaluator`
(same family, different seed/width) and `independent evaluator` (patch transformer,
morphology-feature gradient boosting, optionally a public foundation model). The
word "independent" is reserved for the latter, and the analysis plan fixes the
label before Fold 10 is unlocked.

---

## 2. Measurement validity

### M1 — windows are anatomically wrong — **CONFIRMED**

`phase10b_dissociation.py:69-73` (identical at `phase10f:181-185`, `phase10d:66-71`,
`phase10c:74-79`):

* `tp_base = np.mean(X8[i, 1:, p-25:p-15], axis=1)` → R−250…R−150 ms. At 60-100 bpm
  this window sits in the P wave / PR segment, not the TP segment. The variable is
  named `tp_base` but is never TP.
* `st_val = np.mean(X8[i,1:,p+6:p+11]) - tp_base` → R+60…R+110 ms. The comment at
  `:47` calls it "J+60" but no J point is ever detected; at 100 Hz, R+60 ms is still
  inside the QRS for a wide complex.
* `qrs_val = max(p-5:p+6) - min(p-5:p+6)` → ±50 ms, so any QRS longer than ~100 ms
  is truncated, biasing the QRS ratio downward exactly in the bundle-branch-block
  records that carry `CD`.
* `:210-211` "inferior ST" is `st_rec[:, 0]`, i.e. lead **II only**; III and aVF are
  never computed.

**V5 disposition:** `morphology/features.py` — median beat, derivative-threshold
J-point detection on the real median beat, baseline at the PQ junction
(`[QRS_onset−40 ms, QRS_onset−10 ms]`, with a PR-segment option), ST at J and
J+60 ms (J+40 ms also reported), QRS from onset to J (no fixed window), III/aVF
derived from I and II (`expand_derived_leads`). Verified on synthetic signals with
known offsets: mean |error| 0.0027 mV for ST and 0.0011 mV for T
(`results/morphology_validation/synthetic/SYNTHETIC_VALIDATION_REPORT.md`).

### M2 — Chinese QRS ratio blown up by zero-filled leads — **CONFIRMED**

* `phase10f_unseen_confirm.py:55`: `np.nan_to_num(rec.p_signal[:, LEAD_IDX], 0.0)`
  turns missing/undefined samples into flat segments.
* `:232`: `qrs_rat = mean(qrs_l1) / np.maximum(mean(qrs_r), 1e-4)`.
  With a flat real lead, the denominator collapses and the ratio explodes.
* `FINAL_MANUSCRIPT_NUMERICAL_AUDIT.csv` records mean QRS ratio 120.96 (China
  Assessed) and 221.59 (China Full) — physically impossible; a ratio should centre
  on 1.
* 10B uses `+ 1e-6` (`:213`) for the same statistic, which is worse.

**V5 disposition:** NaN is never imputed (`preprocess_record` raises); flat or
unmeasurable leads are flagged, not filled; QRS ratio is the **median** over leads
whose real QRS ≥ 0.05 mV, and returns NaN when no lead qualifies
(`tests/test_metrics.py::test_qrs_ratio_*`). Median + IQR is what gets reported.

### M3 — preprocessing differs between cohorts — **CONFIRMED**

* `phase10f:56`: `ds = sig.reshape(1000, 5, 8).mean(axis=1).T` — 5-point boxcar
  decimation from 500 Hz with no anti-alias filter; content above 50 Hz folds back
  into the band.
* PTB-XL used the official 100 Hz release, i.e. a different filter chain.
* R peaks detected on `np.abs(lead1)` (`phase10b:61`, `phase10f:175`) — for a
  predominantly negative QRS the detector locks onto the S wave, and a tall T wave
  can be picked as a peak.

**V5 disposition:** both cohorts decoded from 500 Hz and passed through the same
`preprocess_record` (0.5 Hz zero-phase high-pass → 50 Hz notch →
`resample_poly(up=1, down=5)`, Kaiser-windowed FIR). Test
`test_resample_anti_aliased_no_boxcar` asserts a 70 Hz component is suppressed to
< 0.02 mV, which a boxcar would pass. Peak detection never uses `abs`; candidate
peak sets (both polarities plus an analytic Pan–Tompkins detector) are scored on RR
plausibility (`_rr_score`), so a spurious T-wave pick loses to a regular series.

### M4 — one table row, three pipelines — **CONFIRMED**

`MANUSCRIPT_ENGLISH_NPJDM_FINAL.md:49-58`, `UNet_1D (L1)` row:

| column | value | actual source |
|---|---|---|
| MI AUROC | 0.7481 | 10B (`Det8`, seed 2026, width 32) |
| MI Sens | 33.70 | 10E (`ResNet8L`, real-trained) — 10B reports **22.22%** |
| ST MAE | 0.0444 | 10B, **record level** |
| (text, `:44`) ST MAE | 0.0434 | a patient-level analysis whose code is absent |

The DA rows (`0.7708`, `46.67`) come from 10E; the `Aux` DA row (`0.6798`) comes
from 10E. So Table 2 mixes 10B and 10E within the same column while the note
(`:60`) attributes the sensitivity difference to a "calibration".

**V5 disposition:** every table cell is emitted from one results table with an
explicit `evaluator` and `unit` column; the registry refuses a number with no
source.

### M5 — ResNet row reuses UNet probabilities — **CONFIRMED**

`phase10c_shortcut.py:422-425` computes `p_l1_cal`/`p_aux_cal` **once**, from the
UNet, outside the architecture loop; `:439` then uses those same arrays for the
`ResNet_1DGen` row. `PATHOLOGY_PRIOR_IMPRINTING_ANALYSIS.csv` consequently shows
`mean_prob_gain_aux_minus_l1 = 0.3381` for both architectures (and `-0.207`,
`0.1006`, `0.0359` for the other tasks).

**V5 disposition:** predictions are indexed by (architecture, objective, λ, seed);
a fixed-effects table cannot silently reuse another arm's vector because the join
key includes the generator id.

### M6 — effect size below any clinical resolution, with no reference — **CONFIRMED**

`+0.0011 mV` = 0.011 mm of ST deviation. No minimum-detectable-difference analysis
exists, so "worsened ST-segment error" is indistinguishable from measurement noise.
The inferior-lead effect (+0.0073 mV, 0.073 mm) and the Fold 10 effect
(+0.0096 mV, 0.096 mm) are also below the 0.05 mV / 0.5 mm criterion the paper
itself uses to define failure.

**V5 disposition:** split-half measurement-difference analysis on real signals
gives the empirical MDD (95th percentile); every effect is printed next to it, and
the analysis plan fixes the interpretation rule ("no clinically perceptible
difference" when the CI lies below the MDD).

---

## 3. Newly discovered defects

### N1 — "the same model" is three different architectures — **NEW, CRITICAL**

* Fold 9: `phase10b_dissociation.py:135-148` `UNet1D` — no BatchNorm, three levels
  with `MaxPool1d(2)`/`ConvTranspose1d(2, stride=2)`.
* Fold 10 + China: `phase10f_unseen_confirm.py:93-106` `UNet1DGen` — BatchNorm
  everywhere, stride-2 encoder, two `ResBlock1D` in the bottleneck, different
  decoder widths.
* `ResNet_1D` exists only in 10B; 10F evaluates the UNet only, so the architecture
  comparison in Table 2 was never carried to the confirmation cohorts.

The models are re-trained inside 10F (`fit_gen`, `:129-148`) rather than loaded
from the 10B artefacts (`v4_phase10b_gens.npz` is written but never read in 10F).
Fold 9, Fold 10 and China results therefore come from three separately defined
networks that share a label. This is a stronger version of C1 and independently
fatal to the "same model, same definition" claim in the abstract.

**V5 disposition:** generators live in `src/medrescope/models/generators/` with a
registry keyed by name and a `config_hash`; checkpoints are loaded, never re-created,
and a cohort evaluation asserts the checkpoint hash matches the one used on Fold 9.

### N2 — "90% specificity" is not the achieved specificity — **NEW**

Thresholds are computed on **real** Fold 8/9 negatives, then applied to
**generated** waveforms. The score distributions differ, so the achieved
specificity is not 90%. `V4_EXTERNAL_UNSEEN_CONFIRMATION.csv` gives, for MI:

| cohort | arm | nominal spec | achieved spec |
|---|---|---|---|
| Fold 10 | `UNet_L1` | 90% | **81.67%** |
| Fold 10 | `UNet_Aux` | 90% | 89.81% |
| China Full | `UNet_L1` | 90% | **84.36%** |
| China Full | `UNet_Aux` | 90% | **80.87%** |
| China Full | `Lead_I_Only` | 90% | 89.58% |

Sensitivity at a nominal 90% specificity is therefore not comparable across arms:
`UNet_L1` is being credited with sensitivity at an easier operating point. This
affects Table 2, Fig. 5 and the "error reduction" percentages derived from it.

**V5 disposition:** threshold input domain is declared in the config
(`thresholds.frozen_on`) and, where a detector is evaluated on generated data, the
threshold is frozen on generated Fold 8/8b data; `apply_threshold` returns the
achieved sensitivity **and** specificity with numerator/denominator, and
threshold-free AUROC/AUPRC are reported alongside.

### N3 — nominal reproducibility is defeated by where the seed is set — **NEW**

* `phase10e_correction.py:63-65`: `torch.manual_seed(seed)` **then**
  `m = ResNetK(...)` → reproducible.
* `phase10c_shortcut.py:193`: `fit_torch_clf(ResNet8L(32), ...)` — the model is
  constructed at the call site, **before** `fit_torch_clf` calls
  `torch.manual_seed(seed)` (`:142-143`), so weight initialisation depends on
  whatever RNG state the previous cells left behind.

Both are labelled "seed 3001". They yield different DA detectors — 0.7708 AUROC in
10E vs 0.7732 in 10C — which is the discrepancy W10 attributes to a reporting
error. It is a determinism defect, not a typo.

**V5 disposition:** a single `set_seed()` is called immediately before instantiation
inside the factory; every unit's seed is recorded in the manifest; a repeat-run
test asserts metric agreement within a documented tolerance.

### N4 — two more morphology implementations — **NEW**

`metrics` aside, the ST measurement exists at least four times:
`phase10b:44-86`, `phase10f:168-190`, `phase10d:45-87`, `phase10c:58-87`, plus
`plot_figures_final.py:206-211` (`quick_st`) and a Figure-4c patient de-duplication
rule (`:202-203`) that differs from the one described in the Methods. Any change to
the "ruler" would have to be made in six places, and Fig. 4c is computed with a
different implementation from the numbers it is plotted next to.

**V5 disposition:** one implementation; a test greps the source for duplicate
dictionary keys / feature functions and the figure code imports the module.

### N5 — figure scripts cannot run from the package — **NEW (extends W15)**

`plot_figures_final.py` requires `ptbxl_100hz_8leads.dat`, `v4_phase10b_gens.npz`
and `v4_rep_waveform_example.npz` from `/Volumes/KINGSTON/MedReScope_CACHE`. None
are in the package, and `v4_rep_waveform_example.npz` is not produced by any
script in the package either. `run_all_reproduce.sh` executes the phase scripts in
order but never creates these caches, so it cannot succeed on a clean machine.

---

## 4. Methodology / writing issues (W1–W18)

| ID | Verified? | Evidence |
|---|---|---|
| W1 | CONFIRMED | `SEED = 42` throughout 10B (`:12`); single λ per arm; no seed replication anywhere |
| W2 | CONFIRMED | AUROC differences have no CI/test in 10B/10E; `FINAL_MANUSCRIPT_NUMERICAL_AUDIT.csv` adds them but was produced outside the package (C3) |
| W3 | CONFIRMED | No ridge/linear or class-conditional template baseline anywhere in the six phase scripts |
| W4 | CONFIRMED | No Bland–Altman or error-on-truth regression; `Presacan 2025` is cited only qualitatively (manuscript `:94`) |
| W5 | CONFIRMED | Manuscript `:126` and `:87`: "0.5 mm [8]" and "specialized-lead guidelines". The Fourth Universal Definition uses 0.05 mV as the threshold for horizontal/downsloping ST **depression**; ST **elevation** thresholds are 0.1 mV in most leads and 0.15–0.25 mV in V2–V3 (age/sex dependent) |
| W6 | CONFIRMED | `:41` "Conductance disturbance (CD)"; also in Table 1 and the supplementary |
| W7 | CONFIRMED | References `:152` cite only Zheng 2020 (10,646-patient subset). Verified on PhysioNet: the archive used is v1.0.0 (45,152 records), citation Zheng, Guo & Chu 2022, doi:10.13026/wgex-er52 (DataCite resolves); the platform citation Goldberger et al., *Circulation* 101:e215 (2000), doi:10.1161/01.CIR.101.23.e215 is missing |
| W8 | CONFIRMED — and it strengthens the paper | PhysioNet dataset page: "12-lead ECGs of **45,152 patients**" and "This database consists of 45,152 patient ECGs"; one record per patient. See `DATA_PROVENANCE.md` for the quoted text and URL |
| W9 | CONFIRMED | No mention of MCMA/ECGGenEval (arXiv 2407.11481) in `REFERENCES.bib` or either manuscript; the three-layer claim overlaps that benchmark |
| W10 | CONFIRMED | Abstract = **139 words** (computed); text `:86` says Lead II restores 0.8713 (Fold 10) / 0.8718 (China) but the abstract says "0.8718–0.8962"; DA AUROC 0.7732 in text `:65` vs 0.7708 in Table 2 (see N3) |
| W11 | CONFIRMED | `Aux_Clf_plus_L1`, `PhysOK`, `State B`, `DEV_TRAIN`, `CALIBRATION`, `INTERNAL_LOCKED_TEST` appear throughout the manuscript body |
| W12 | CONFIRMED | `TITLE_PAGE.docx` has no author block; cover letter is signed "The Study Authors" |
| W13 | CONFIRMED | `FINAL_EDITORIAL_REVIEW_REPORT.md` and `FINAL_PUBLICATION_READINESS_REPORT.md` are self-produced and are cited in `FINAL_SUBMISSION_CHECKLIST.md` as evidence of readiness |
| W14 | CONFIRMED | `SOURCES/SUPPLEMENTARY_INFORMATION_NPJDM_FINAL.md:28` lists `FINAL_CLINICAL_LABEL_AUDIT.md`, which does not exist in the package |
| W15 | CONFIRMED | Six scripts hardcode `/Users/lisa/.gemini/antigravity/scratch/MedReScope` and `/Volumes/KINGSTON/MedReScope_CACHE`; no download or preprocessing step; `requirements.txt` is unpinned for numpy/pandas/pyarrow and pins scipy 1.13.1 against the manuscript's stated environment |
| W16 | CONFIRMED | No TRIPOD+AI checklist in the package |
| W17 | CONFIRMED | All primary claims rest on Fold 9, which the Methods (`:111`) define as "calibration and mechanistic evaluation"; the test fold is Fold 10 |
| W18 | CONFIRMED | `MANUSCRIPT_REVISION_CHANGELOG.md` and `10A_AUDIT/V4_FINAL_DATA_AND_LABEL_AUDIT.md` show a V2→V4 history and 14,999 previously exposed Chinese records, but neither manuscript discloses the analysis history |

---

## 5. What this means for the V4 conclusion

The *direction* of the reported effects is not obviously an artefact: ST error and
QRS ratio move consistently across cohorts, and the `L1` vs `Aux` contrast is
internally coherent within Fold 9. But:

1. the effect sizes are at or below the measurement resolution (M6);
2. the diagnostic gains are measured by an architecture-aligned detector (C6) at
   an operating point that is not 90% specificity (N2);
3. the confirmation cohorts use different networks from the discovery cohort (N1);
4. the mechanism claim is unfalsifiable as implemented (C4).

Any of (1)–(4) alone would force a rewrite of the abstract. V5 therefore treats the
V4 result as a hypothesis to be re-tested, not a result to be reproduced.
