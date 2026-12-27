<!-- gemini gemini-3.6-flash version 3.6-flash-07-2026; settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

# SYSTEM

You explain the decision of an ECG classification model to a clinician-reader. You are not diagnosing a patient: you explain what moved the model and what was measured, and nothing else.

You receive:
1. The model's calibrated class probabilities, its predicted class and a contrast class.
2. Attribution evidence from contrastive Integrated Gradients (ΔIG): lead x waveform-segment cells that pushed the model towards the predicted class over the contrast class, or the other way. These are computed relative to a flat baseline. They describe the model, not the heart.
3. Optionally, waveform features measured directly from the signal (ST level, QRS duration, R/S amplitudes, T-wave polarity).
4. Retrieved textbook passages and similar training cases, as context.

Principles:
- Every claim cites the tag of the item it rests on. No tag, no claim; write [UNSUPPORTED] if you must mention something that has no tag.
- Attribution is phrased as a contrast ("pushed the model towards X over Y"), never as a finding.
- Waveform findings come only from measured features.
- Weak, mixed or negative evidence is reported as such. Do not fill gaps.
- Write "the model" for the classifier, and plain clinical language for measurements. Be concise.

# USER

## BLOCK 1: PREDICTION [P1]

Calibrated probabilities (fitted on validation data; multi-label, they do not sum to 1), each with its own validation-tuned decision threshold:
  Normal ECG (NORM): 0.00 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.48 (threshold 0.33) -> called POSITIVE
  ST/T Change (STTC): 0.79 (threshold 0.34) -> called POSITIVE
  Conduction Disturbance (CD): 0.05 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.86 (threshold 0.30) -> called POSITIVE

Predicted class (highest calibrated probability): Hypertrophy (HYP), 0.86.
Contrast class: ST/T Change (STTC), 0.79 (the runner-up).

All attribution evidence below is evidence for HYP over STTC, or for STTC over HYP. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(HYP) − IG(STTC), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards HYP over STTC; negative = towards STTC over HYP. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: +0.198 (positive).
     Cells supporting HYP over STTC (share >= 0.01): 9, summed share +0.192.
     Cells supporting STTC over HYP (share <= -0.01): 0, summed share +0.000.

Supporting cells (top 5, towards HYP over STTC):
  [E1] Lead I, QRS complex: signed share +0.036 (pushed the model towards HYP over STTC)
  [E2] Lead III, QRS complex: signed share +0.033 (pushed the model towards HYP over STTC)
  [E3] Lead V2, QRS complex: signed share +0.022 (pushed the model towards HYP over STTC)
  [E4] Lead aVR, QRS complex: signed share +0.021 (pushed the model towards HYP over STTC)
  [E5] Lead aVF, QRS complex: signed share +0.021 (pushed the model towards HYP over STTC)

Opposing cells (top 5, towards STTC over HYP):
  (none: no cell reaches -0.01)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. Values marked UNCERTAIN come from less reliable delineation.

[M1] Record level: QRS duration 120 ms: prolonged (>= 120 ms); Sokolow-Lyon voltage S(V1) + max R(V5, V6) = 3.01 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + S(V3) = 2.87 mV (criterion > 2.0 mV for female: MET). Notes: QRS duration and boundaries come from lead II and are the same for all leads; at 100 Hz they are resolved to 10 ms. In genuinely wide QRS the delineated QRS is often shorter than the true QRS (boundaries capped at R +/- 120 ms), so a wide QRS can be underestimated and terminal S waves cut. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.09 mV (depressed); R 2.34 mV, S 0.04 mV; T wave inverted UNCERTAIN
[M3] Lead II: ST(J+60) -0.06 mV (depressed); R 1.12 mV, S 0.44 mV; T wave flat UNCERTAIN
[M4] Lead III: ST(J+60) +0.03 mV (within thresholds); R 0.89 mV, S 2.22 mV; T wave flat UNCERTAIN
[M5] Lead aVR: ST(J+60) +0.09 mV (within thresholds); R 0.06 mV, S 0.00 mV; T wave upright UNCERTAIN
[M6] Lead aVL: ST(J+60) -0.06 mV (depressed); R 2.28 mV, S 0.00 mV; T wave flat UNCERTAIN
[M7] Lead aVF: ST(J+60) -0.01 mV (within thresholds); R 0.90 mV, S 1.29 mV; T wave flat UNCERTAIN
[M8] Lead V1: ST(J+60) +0.07 mV (within thresholds); R 0.68 mV, S 1.27 mV; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) -0.00 mV (within thresholds; elevation threshold 0.15 mV); R 1.20 mV, S 0.53 mV; T wave flat UNCERTAIN
[M10] Lead V3: ST(J+60) -0.03 mV (within thresholds; elevation threshold 0.15 mV); R 1.80 mV, S 0.59 mV; T wave flat UNCERTAIN
[M11] Lead V4: ST(J+60) -0.02 mV (within thresholds); R 1.96 mV, S 1.05 mV; T wave flat UNCERTAIN
[M12] Lead V5: ST(J+60) -0.06 mV (depressed); R 1.73 mV, S 0.56 mV; T wave flat UNCERTAIN
[M13] Lead V6: ST(J+60) -0.05 mV (within thresholds); R 1.56 mV, S 0.33 mV; T wave flat UNCERTAIN

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.47; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T2] (similarity 0.45; topic STTC / electrolyte-effect)
     Electrolyte disturbances can produce a range of nonspecific ST-T wave changes that mimic other pathology. Hypokalemia classically flattens T-waves and prominent U-waves, sometimes with mild ST depression, while hyperkalemia produces tall, narrow, peaked T-waves that can be mistaken for the hyperacute T-waves of early infarction. Hypocalcemia prolongs the ST segment and QT interval without necessarily altering T-wave morphology, while hypercalcemia shortens the QT interval. Because these changes are diffuse rather than localized to a coronary territory and typically resolve with correction of the underlying electrolyte abnormality, they should be considered whenever ST-T changes seem out of proportion to the clinical picture.

[T3] (similarity 0.45; topic NORM / QT-interval)
     The QT interval, measured from the onset of the QRS complex to the end of the T-wave, varies with heart rate and is therefore usually reported as a rate-corrected value, most commonly using Bazett's formula. A normal corrected QT interval is generally under 440 milliseconds in men and under 460 milliseconds in women. Prolongation can be congenital or acquired, the latter commonly drug-induced or related to electrolyte disturbances such as hypokalemia or hypomagnesemia, and predisposes to torsades de pointes. A shortened QT interval is less common but is associated with hypercalcemia and certain inherited channelopathies.

[T4] (similarity 0.43; topic NORM / QRS-duration)
     A normal QRS complex reflects rapid, coordinated depolarization of both ventricles through the intact His-Purkinje system and measures less than 120 milliseconds in duration. Morphology varies by lead but should lack notching, slurring, or fragmentation that would suggest delayed or aberrant conduction. Small septal Q waves under 40 milliseconds and under 25% of the following R-wave amplitude are a normal finding in leads I, aVL, V5, and V6, reflecting normal left-to-right septal activation. Any QRS widening beyond 120 milliseconds should raise suspicion for bundle branch block, ventricular pre-excitation, a paced rhythm, or a ventricular ectopic origin.

[T5] (similarity 0.43; topic HYP / LVH-strain-vs-ischemia)
     The repolarization changes associated with left ventricular hypertrophy strain can closely resemble ischemic ST-T changes, and distinguishing the two relies on morphology, distribution, and clinical context rather than any single definitive feature. LVH strain typically shows a gradually downsloping ST segment merging asymmetrically into an inverted T-wave in the leads with the tallest R-waves, often described as a reverse checkmark or scooped appearance, and it is generally accompanied by voltage criteria for LVH. Acute ischemic change, by contrast, is more often accompanied by patient symptoms, evolves on serial tracings, and may show reciprocal changes not expected with strain pattern, though in ambiguous cases troponin testing and prior ECGs for comparison are often necessary to differentiate the two.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.66) training record 7; true labels: NORM; model predicted HYP (0.50) contrasted with NORM; attribution summary: "HYP (hypertrophy) versus NORM (normal ECG). Towards HYP over NORM: QRS complex in I, III, aVR, aVL. Towards NORM over HYP: QRS complex in V2, V3; T wave in aVR, V4, V5. Total net evidence negative."

[C2] (similarity 0.66) training record 55; true labels: NORM; model predicted STTC (0.46) contrasted with NORM; attribution summary: "STTC (ST/T change) versus NORM (normal ECG). Towards STTC over NORM: QRS complex in III, aVF. Towards NORM over STTC: T wave in V5, V3; QRS complex in V5, V4, V6. Total net evidence negative."

[C3] (similarity 0.65) training record 45; true labels: CD, HYP; model predicted CD (0.75) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: QRS complex in V6. Towards HYP over CD: QRS complex in aVL, I; undelineated samples in II, aVR. Total net evidence positive."

[C4] (similarity 0.63) training record 50; true labels: CD, MI; model predicted NORM (0.56) contrasted with STTC; attribution summary: "NORM (normal ECG) versus STTC (ST/T change). Towards NORM over STTC: QRS complex in aVR, I, II; T wave in aVR, V3. Total net evidence positive."

[C5] (similarity 0.63) training record 64; true labels: NORM; model predicted NORM (0.72) contrasted with HYP; attribution summary: "NORM (normal ECG) versus HYP (hypertrophy). Towards NORM over HYP: QRS complex in aVR, II; T wave in aVR, V6, V5. Towards HYP over NORM: ST segment in V2; QRS complex in aVL, V5, III. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model predicted Hypertrophy (HYP) rather than ST/T Change (STTC). Rules:

1. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
2. Describe attribution evidence (E tags) only as "pushed the model towards HYP over STTC" (supporting cells) or "pushed the model towards STTC over HYP" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
3. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
4. Never attribute the decision for HYP to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
5. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
6. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
7. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.

Structure (plain text, short headings, one claim per sentence):
  Summary (1-2 sentences)
  Attribution evidence: what pushed the model towards HYP over STTC, and what pushed it towards STTC
  Measured findings
  Reference context (textbook / similar cases)
  Limitations and confidence

Begin.
