# Post-hoc checks after the record-2727 walkthrough (EXPLORATORY)

Not pre-registered: thought of after the fold-10 results were known. Computed from saved outputs only; no model was run and nothing frozen changed. Do not use these numbers to choose or tune anything.

## 1. Raw-logit order against calibrated order (fold 10, `bce_full_seed42`)

**145/2158 (6.7%)** records have the predicted class BELOW the contrast class in raw logits, the reverse of the calibrated order. ΔIG decomposes raw logits (relative to a flat baseline), while the prompt says the predicted class scored higher; in these records that is true only after calibration.

| group | reversed |
|---|---|
| contrast = runner-up | 145/1556 (9.3%) |
| contrast = confusable | 0/602 (0.0%) |
| predicted NORM | 68/1061 (6.4%) |
| predicted MI | 8/342 (2.3%) |
| predicted STTC | 69/379 (18.2%) |
| predicted CD | 0/302 (0.0%) |
| predicted HYP | 0/74 (0.0%) |
| the 60 hallucination-study records | 3/60 (5.0%) |

## 2. Wrong-class-pair attribution statements (hallucination study, 60 records)

| | B (with retrieved cases) | E (no retrieved cases) |
|---|---|---|
| "X over Y" statements | 477 | 335 |
| **wrong class pair** | **80** | **0** |
| lines containing one | 51 | 0 |
| records affected | 29/60 | 0/60 |

Of B's 80 wrong-pair statements, compared with that record's five retrieved case summaries:

| match | own cases | control: another record's cases |
|---|---|---|
| verbatim | 66/80 (82.5%) | 0/80 (0.0%) |
| near-verbatim | 3/80 (3.8%) | 8/80 (10.0%) |
| no match | 11/80 (13.8%) | 72/80 (90.0%) |

69 of the 69 copied statements sit on a line that itself mentions a training record or case, so the report presents them as belonging to a retrieved case rather than to this record.

Statement, wrong pair, verbatim and near-verbatim (ratio >= 0.9) are defined in `scripts/posthoc_demo_checks.py`.

Statements with no match:

- **19256** (MI vs NORM; best ratio 0.39): Training record 8842: Similar to this record, the model was pushed towards Myocardial Infarction (MI) over ST/T Change (STTC).
- **17404** (MI vs CD; best ratio 0.58): This record shows strong support for MI over HYP, including QRS complexes in V2, V4, and V1, and T waves in V3.
- **21555** (STTC vs HYP; best ratio 0.87): towards MI over CD: QRS complex in V3, V1; ST segment in V1, V2, aVR.
- **21555** (STTC vs HYP; best ratio 0.81): towards CD over NORM: QRS complex in V3, V5, V1, aVR; ST segment in V1, V2, a
- **9875** (CD vs MI; best ratio 0.42): - **Training Record 9884:** Similar to this record, but attributed towards NORM over MI.
- **9875** (CD vs MI; best ratio 0.38): - **Training Record 3951:** Similar to this record, but attributed towards CD over NORM.
- **9875** (CD vs MI; best ratio 0.41): - **Training Record 11627:** Similar to this record, but attributed towards NORM over MI.
- **9875** (CD vs MI; best ratio 0.42): - **Training Record 3556:** Similar to this record, but attributed towards NORM over MI.
- **9875** (CD vs MI; best ratio 0.41): - **Training Record 10432:** Similar to this record, but attributed towards NORM over MI.
- **2767** (CD vs NORM; best ratio 0.36): - **Training record 18872**: Similar to this record, but the model predicted NORM (0.96) over MI, with strong evidence for NORM (C1).
- **2767** (CD vs NORM; best ratio 0.41): - **Training record 17280**: Similar to this record, but the model predicted MI (0.86) over NORM, with strong evidence for MI (C2).
