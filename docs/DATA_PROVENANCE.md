# Data provenance and citation record

All statements below were checked against the live PhysioNet pages on 2026-12-07.
Quoted text is copied verbatim. DOIs were resolved through Crossref / DataCite.

---

## 1. PTB-XL

* Record: PTB-XL v1.0.3, PhysioNet. https://physionet.org/content/ptb-xl/1.0.3/
* Citation: Wagner, P. et al. PTB-XL, a large publicly available electrocardiography
  dataset. *Sci. Data* **7**, 154 (2020). doi:10.1038/s41597-020-0495-6 — **verified**
  (Crossref: title and journal match).
* Content used: `records500/` (500 Hz native), `ptbxl_database.csv`,
  `scp_statements.csv`.
* Splits: the official `strat_fold` field is used unchanged (1–10), patient-level.
  Folds 1–7 train, 8 validation (split into 8a/8b by patient), 9 development and
  mechanism, 10 locked test.
* Labels: the five diagnostic superclasses come from `scp_statements.csv`
  (`diagnostic_class`), aggregated per record as multilabel, as in the original
  publication. Records whose statements carry no diagnostic superclass are not
  NORM by default; NORM requires at least one `NORM` statement.

## 2. Chinese 12-lead archive

* Record: "A large scale 12-lead electrocardiogram database for arrhythmia study"
  v1.0.0, PhysioNet. https://physionet.org/content/ecg-arrhythmia/1.0.0/
* Citation (required, per the dataset page):
  Zheng, J., Guo, H., & Chu, H. (2022). *A large scale 12-lead electrocardiogram
  database for arrhythmia study* (version 1.0.0). PhysioNet. RRID:SCR_007345.
  doi:10.13026/wgex-er52 — **verified** against DataCite (title matches).
* Underlying paper for the 10,646-patient subset: Zheng, J. et al. A 12-lead
  electrocardiogram database for arrhythmia research covering more than 10,000
  patients. *Sci. Data* **7**, 48 (2020). doi:10.1038/s41597-020-0386-x —
  **verified**. This paper describes the earlier, smaller release and must not be
  cited as the source of the 45,152-record archive.
* Platform citation (required by PhysioNet): Goldberger, A. et al. PhysioBank,
  PhysioToolkit, and PhysioNet: components of a new research resource for complex
  physiologic signals. *Circulation* **101**, e215–e220 (2000).
  doi:10.1161/01.CIR.101.23.e215 — **verified** (Crossref).
* Recording properties stated on the page: 500 Hz, 10 s, amplitude unit microvolt,
  A/D resolution 4.88 µV/bit, WFDB format, SNOMED-CT codes in the header together
  with age and sex. The reader therefore verifies the declared unit and converts
  µV → mV explicitly; it never assumes a scale.

### 2.1 Patient-level vs record-level (brief item W8)

Verbatim from the dataset description:

> "we collected and disseminated this novel database that contains 12-lead ECGs of
> **45,152 patients** with a 500 Hz sampling rate"

> "This database consists of **45,152 patient ECGs**."

Implication: the archive is described as **one ECG per patient**, so a record
identifier is a patient identifier and the external analysis can be reported at
patient level. This **strengthens** the V4 external validation, which described the
cohort as record-level because "longitudinal patient identifiers are unavailable".

Residual uncertainty, to be stated in the manuscript: the archive provides no
longitudinal patient ID, so the 1:1 mapping is an inference from the dataset
description rather than something the data can demonstrate. Consequence for V5:
external results are reported as patient-level, with the PhysioNet sentence quoted
in the Methods and the caveat stated once. The locked cohort definition
(30,152 records) is unchanged, so the effective N does not change — only the
label attached to it.

### 2.2 Locked cohort and the previously exposed records

`REPRODUCIBILITY_PACKAGE/data_processed_and_results/10A_AUDIT/v4_unseen_30152_registry.parquet`
defines 30,152 records never used before V4. The complement, 14,999 records, was
used in the V2/V3 development iterations (see `V4_FINAL_DATA_AND_LABEL_AUDIT.md`).
V5 preserves that firewall: the 14,999 records are not read for development, model
selection or threshold setting, and the disclosure goes into the analysis-history
section (brief item W18).

Note that 45,152 = 14,999 + 30,152 + 1, the single record excluded for a malformed
date. The QC flow must reproduce this arithmetic exactly (`results/qc/QC_FLOW.csv`).

### 2.3 Label mapping and the rhythm-only discrepancy

V4 reports 56.08% rhythm-only records; Zhang et al. 2026 (*Front. Cardiovasc. Med.*)
report 41.8% on the same archive. The difference must be traced to the mapping
definition before either number is quoted:

* V4 counts a record as "assessed" only if it carries a morphological SNOMED-CT
  code (`MI`, `STTC`, `CD`, `HYP`) **or** `SR`; everything else is "rhythm-only
  unknown".
* Zhang et al. may count `SR` co-occurring with rhythm codes as assessed, and/or
  use a different SNOMED-to-superclass table.

V5 action: `configs/label_map_china.csv` records every SNOMED code, its name, its
superclass and the rule that produced the mapping; two reviewers sign off; the
rhythm-only percentage is recomputed from that table and the definitional
difference from Zhang et al. is stated explicitly in the Methods.

---

## 3. Reference verification policy

Every reference added in V5 must resolve to a registered DOI and its abstract must
support the sentence it is attached to. Reference checks are logged in
`docs/REFERENCE_VERIFICATION.csv` with columns
`citation_key, doi, resolver, resolved_title, claim_supported`.

Verified so far:

| key | DOI | status |
|---|---|---|
| `wagner2020ptbxl` | 10.1038/s41597-020-0495-6 | verified |
| `zheng2020sci_data` | 10.1038/s41597-020-0386-x | verified |
| `zheng2022physionet` | 10.13026/wgex-er52 | verified (DataCite) |
| `goldberger2000physionet` | 10.1161/01.CIR.101.23.e215 | verified |
| `collins2024tripod` | 10.1136/bmj-2023-078378 | verified |
| `mason2024npjdm` | 10.1038/s41746-024-01193-7 | verified |
| `holm1979` | — (book/journal article, no DOI) | cite by volume/page |
| `wilcoxon1945` | — (no DOI) | cite by volume/page |

Outstanding (DOI must be resolved before the reference is used):
Presacan et al. 2025; Zhang et al. 2026; Thygesen et al. 2018 (Fourth Universal
Definition); MCMA/ECGGenEval (arXiv 2407.11481 / PMC12912321); Presacan's
regression-to-the-mean analysis; the smartwatch sequential multi-lead studies.
No placeholder reference may enter a manuscript draft.
