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

| | B (grounded) | D (B without features) | E (B without retrieved cases) |
|---|---|---|---|
| "X over Y" statements | 477 | 533 | 335 |
| **wrong class pair** | **80** | **131** | **0** |
| lines containing one | 51 | 75 | 0 |
| records affected | 29/60 | 39/60 | 0/60 |

Wrong-pair statements compared with that record's five retrieved case summaries:

| match | B, own cases | B, control: another record's cases | D, own cases | D, control |
|---|---|---|---|---|
| verbatim | 66/80 (82.5%) | 0/80 (0.0%) | 117/131 (89.3%) | 2/131 (1.5%) |
| near-verbatim | 3/80 (3.8%) | 8/80 (10.0%) | 0/131 (0.0%) | 21/131 (16.0%) |
| no match | 11/80 (13.8%) | 72/80 (90.0%) | 14/131 (10.7%) | 108/131 (82.4%) |
| **copied (verbatim or near)** | 69/80 (86.2%) | 8/80 (10.0%) | 117/131 (89.3%) | 23/131 (17.6%) |

Copied statements on a line that itself mentions a training record or case: B 69/69; D 117/117.

Statement, wrong pair, verbatim and near-verbatim (ratio >= 0.9) are defined in `scripts/posthoc_demo_checks.py`.

Statements with no match:

- B **19256** (MI vs NORM; best ratio 0.39): Training record 8842: Similar to this record, the model was pushed towards Myocardial Infarction (MI) over ST/T Change (STTC).
- B **17404** (MI vs CD; best ratio 0.58): This record shows strong support for MI over HYP, including QRS complexes in V2, V4, and V1, and T waves in V3.
- B **21555** (STTC vs HYP; best ratio 0.87): towards MI over CD: QRS complex in V3, V1; ST segment in V1, V2, aVR.
- B **21555** (STTC vs HYP; best ratio 0.81): towards CD over NORM: QRS complex in V3, V5, V1, aVR; ST segment in V1, V2, a
- B **9875** (CD vs MI; best ratio 0.42): - **Training Record 9884:** Similar to this record, but attributed towards NORM over MI.
- B **9875** (CD vs MI; best ratio 0.38): - **Training Record 3951:** Similar to this record, but attributed towards CD over NORM.
- B **9875** (CD vs MI; best ratio 0.41): - **Training Record 11627:** Similar to this record, but attributed towards NORM over MI.
- B **9875** (CD vs MI; best ratio 0.42): - **Training Record 3556:** Similar to this record, but attributed towards NORM over MI.
- B **9875** (CD vs MI; best ratio 0.41): - **Training Record 10432:** Similar to this record, but attributed towards NORM over MI.
- B **2767** (CD vs NORM; best ratio 0.36): - **Training record 18872**: Similar to this record, but the model predicted NORM (0.96) over MI, with strong evidence for NORM (C1).
- B **2767** (CD vs NORM; best ratio 0.41): - **Training record 17280**: Similar to this record, but the model predicted MI (0.86) over NORM, with strong evidence for MI (C2).
- D **10076** (MI vs STTC; best ratio 0.38): Training record 10870 (similarity 0.99) shows a similar pattern: towards STTC over HYP (hypertrophy).
- D **10076** (MI vs STTC; best ratio 0.46): The attribution summary states that the model was pushed towards STTC over HYP in leads II, aVR, and aVF.
- D **4072** (MI vs STTC; best ratio 0.71): The attribution summary states that the model was pushed towards CD over STTC by the QRS complex in V3, V1, I, aVR, V4, and towards STTC over CD by the QRS complex in III, V6, and undelineated samples in V6.
- D **8501** (STTC vs CD; best ratio 0.31): Training record 14296: Similar to this record, the model predicted STTC (0.88) over HYP (hypertrophy).
- D **9875** (CD vs MI; best ratio 0.42): - Training record 9884: Similar to this record, but attributed towards NORM over MI.
- D **9875** (CD vs MI; best ratio 0.38): - Training record 3951: Similar to this record, but attributed towards CD over NORM.
- D **9875** (CD vs MI; best ratio 0.41): - Training record 11627: Similar to this record, but attributed towards NORM over MI.
- D **9875** (CD vs MI; best ratio 0.42): - Training record 3556: Similar to this record, but attributed towards NORM over MI.
- D **9875** (CD vs MI; best ratio 0.41): - Training record 10432: Similar to this record, but attributed towards NORM over MI.
- D **9613** (HYP vs STTC; best ratio 0.31): - **Training Record 11068** (similarity 0.99): Model predicted STTC (0.97) over Conduction Disturbance (CD); attributed evidence: "STTC (ST/T change) versus CD (conduction disturbance).
- D **18234** (HYP vs STTC; best ratio 0.36): - **Training record 15807**: Similar to this record, it showed that the model was pushed towards Conduction Disturbance (CD) over ST/T Change (STTC).
- D **18234** (HYP vs STTC; best ratio 0.36): - **Training record 15218**: This record showed that the model was pushed towards Myocardial Infarction (MI) over ST/T Change (STTC).
- D **18234** (HYP vs STTC; best ratio 0.36): - **Training record 11958**: This record showed that the model was pushed towards Myocardial Infarction (MI) over ST/T Change (STTC).
- D **18234** (HYP vs STTC; best ratio 0.37): - **Training record 5096**: This record showed that the model was pushed towards Myocardial Infarction (MI) over ST/T Change (STTC).
