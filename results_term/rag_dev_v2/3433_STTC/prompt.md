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
  Normal ECG (NORM): 0.01 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.08 (threshold 0.33) -> not called
  ST/T Change (STTC): 0.96 (threshold 0.34) -> called POSITIVE
  Conduction Disturbance (CD): 0.14 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.12 (threshold 0.30) -> not called

Predicted class (highest calibrated probability): ST/T Change (STTC), 0.96.
Contrast class: Conduction Disturbance (CD), 0.14 (the runner-up).

All attribution evidence below is evidence for STTC over CD, or for CD over STTC. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(STTC) − IG(CD), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards STTC over CD; negative = towards CD over STTC. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: -0.031 (NEGATIVE).
     Cells supporting STTC over CD (share >= 0.01): 3, summed share +0.080.
     Cells supporting CD over STTC (share <= -0.01): 5, summed share -0.108.
     Warnings: the record's total net ΔIG is negative: relative to a flat baseline, most attribution points towards the contrast class.

Supporting cells (top 5, towards STTC over CD):
  [E1] Lead V2, QRS complex: signed share +0.035 (pushed the model towards STTC over CD)
  [E2] Lead I, QRS complex: signed share +0.034 (pushed the model towards STTC over CD)
  [E3] Lead aVL, QRS complex: signed share +0.011 (pushed the model towards STTC over CD)

Opposing cells (top 5, towards CD over STTC):
  [E4] Lead aVR, QRS complex: signed share -0.028 (pushed the model towards CD over STTC)
  [E5] Lead V1, QRS complex: signed share -0.026 (pushed the model towards CD over STTC)
  [E6] Lead V4, QRS complex: signed share -0.023 (pushed the model towards CD over STTC)
  [E7] Lead V3, QRS complex: signed share -0.018 (pushed the model towards CD over STTC)
  [E8] Lead V5, QRS complex: signed share -0.013 (pushed the model towards CD over STTC)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. Values marked UNCERTAIN come from less reliable delineation.

[M1] Record level: QRS duration 95 ms: normal (< 110 ms); Sokolow-Lyon voltage S(V1) + max R(V5, V6) = 2.28 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + S(V3) = 1.37 mV (criterion > 2.0 mV for female: not met). Notes: QRS duration and boundaries come from lead II and are the same for all leads; at 100 Hz they are resolved to 10 ms. In genuinely wide QRS the delineated QRS is often shorter than the true QRS (boundaries capped at R +/- 120 ms), so a wide QRS can be underestimated and terminal S waves cut. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.03 mV (within thresholds); R 1.06 mV, S 0.00 mV; T wave flat
[M3] Lead II: ST(J+60) -0.03 mV (within thresholds); R 0.72 mV, S 0.05 mV; T wave flat
[M4] Lead III: ST(J+60) +0.00 mV (within thresholds); R 0.05 mV, S 0.53 mV; T wave flat
[M5] Lead aVR: ST(J+60) +0.03 mV (within thresholds); R 0.02 mV, S 0.42 mV; T wave flat
[M6] Lead aVL: ST(J+60) -0.01 mV (within thresholds); R 0.79 mV, S 0.00 mV; T wave flat
[M7] Lead aVF: ST(J+60) -0.01 mV (within thresholds); R 0.30 mV, S 0.17 mV; T wave flat
[M8] Lead V1: ST(J+60) +0.03 mV (within thresholds); R 0.18 mV, S 1.02 mV; T wave flat
[M9] Lead V2: ST(J+60) +0.03 mV (within thresholds; elevation threshold 0.15 mV); R 0.40 mV, S 0.91 mV; T wave flat
[M10] Lead V3: ST(J+60) -0.00 mV (within thresholds; elevation threshold 0.15 mV); R 0.72 mV, S 0.59 mV; T wave flat
[M11] Lead V4: ST(J+60) -0.04 mV (within thresholds); R 1.57 mV, S 0.31 mV; T wave flat
[M12] Lead V5: ST(J+60) -0.04 mV (within thresholds); R 1.27 mV, S 0.04 mV; T wave flat
[M13] Lead V6: ST(J+60) -0.03 mV (within thresholds); R 1.01 mV, S 0.01 mV; T wave flat

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.41; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T2] (similarity 0.41; topic NORM / QRS-duration)
     A normal QRS complex reflects rapid, coordinated depolarization of both ventricles through the intact His-Purkinje system and measures less than 120 milliseconds in duration. Morphology varies by lead but should lack notching, slurring, or fragmentation that would suggest delayed or aberrant conduction. Small septal Q waves under 40 milliseconds and under 25% of the following R-wave amplitude are a normal finding in leads I, aVL, V5, and V6, reflecting normal left-to-right septal activation. Any QRS widening beyond 120 milliseconds should raise suspicion for bundle branch block, ventricular pre-excitation, a paced rhythm, or a ventricular ectopic origin.

[T3] (similarity 0.40; topic CD / nonspecific-IVCD)
     Nonspecific intraventricular conduction delay describes QRS widening beyond 110 milliseconds that does not fit the classic morphological criteria for left or right bundle branch block, often reflecting diffuse rather than fascicle-specific conduction system disease. It can result from myocardial scarring, cardiomyopathy, electrolyte disturbance, or certain antiarrhythmic and other medications that slow cardiac conduction. Unlike true bundle branch block, the QRS morphology in nonspecific IVCD lacks a single dominant, recognizable pattern, and its clinical significance depends on the degree of widening and the presence of underlying structural heart disease, with marked widening associated with a worse overall cardiac prognosis.

[T4] (similarity 0.39; topic CD / first-degree-AV-block)
     First-degree atrioventricular block is defined by a prolonged PR interval, greater than 200 milliseconds, that remains constant from beat to beat, reflecting delayed but ultimately preserved conduction through the AV node or His-Purkinje system. Every P-wave is still followed by a QRS complex, distinguishing it from higher-grade block where some or all impulses fail to conduct. First-degree block is usually asymptomatic and often an incidental finding, though marked prolongation can occasionally cause a pacemaker-syndrome-like presentation from loss of AV synchrony, and its presence can sometimes herald progression to more advanced conduction disease over time, particularly when due to structural or degenerative conduction system disease.

[T5] (similarity 0.37; topic CD / RBBB)
     Right bundle branch block produces a widened QRS complex with a characteristic rsR' or M-shaped pattern in lead V1, reflecting delayed right ventricular depolarization occurring after the left ventricle has already been activated normally through the intact left bundle. A wide, slurred S-wave is seen in the lateral leads I and V6, corresponding to the terminal rightward and delayed forces. Unlike LBBB, RBBB does not typically obscure the ability to diagnose ST elevation myocardial infarction, since the initial portion of the QRS and the ST segment in the affected leads are less distorted. RBBB can occur as an isolated conduction finding or in association with underlying structural heart disease.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 1.00) training record 12786; true labels: STTC; model predicted STTC (0.93) contrasted with CD; attribution summary: "STTC (ST/T change) versus CD (conduction disturbance). Towards STTC over CD: QRS complex in V2, aVL. Towards CD over STTC: QRS complex in V1, V5, V4, V3, aVR. Total net evidence negative."

[C2] (similarity 1.00) training record 15983; true labels: CD, STTC; model predicted STTC (0.70) contrasted with CD; attribution summary: "STTC (ST/T change) versus CD (conduction disturbance). Towards STTC over CD: QRS complex in V2, I. Towards CD over STTC: QRS complex in V3, V1, V4, V5, aVR. Total net evidence negative."

[C3] (similarity 1.00) training record 21409; true labels: STTC; model predicted STTC (0.91) contrasted with CD; attribution summary: "STTC (ST/T change) versus CD (conduction disturbance). Towards STTC over CD: QRS complex in I, aVR. Towards CD over STTC: QRS complex in V2, aVL, V1, V3; ST segment in V5. Total net evidence negative."

[C4] (similarity 1.00) training record 18750; true labels: CD, HYP, STTC; model predicted STTC (0.93) contrasted with CD; attribution summary: "STTC (ST/T change) versus CD (conduction disturbance). Towards STTC over CD: QRS complex in V3, aVR. Towards CD over STTC: QRS complex in aVL, V2, V4, V5, III. Total net evidence negative."

[C5] (similarity 1.00) training record 21614; true labels: CD, STTC; model predicted STTC (0.61) contrasted with CD; attribution summary: "STTC (ST/T change) versus CD (conduction disturbance). Towards STTC over CD: QRS complex in V2, I. Towards CD over STTC: QRS complex in V4, V5, V3, aVR, II. Total net evidence negative."

## YOUR TASK

Write a short explanation of why the model predicted ST/T Change (STTC) rather than Conduction Disturbance (CD). Rules:

1. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
2. Describe attribution evidence (E tags) only as "pushed the model towards STTC over CD" (supporting cells) or "pushed the model towards CD over STTC" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
3. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
4. Never attribute the decision for STTC to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
5. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
6. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
7. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.
8. THIS RECORD: the total net ΔIG is -0.031 and 3 cell(s) support STTC [E0]. Say so explicitly, early: the evidence is described relative to a flat baseline, and the regions listed mainly argue for CD, not for STTC. Do not invent supporting evidence to fill the gap.

Structure (plain text, short headings, one claim per sentence):
  Summary (1-2 sentences)
  Attribution evidence: what pushed the model towards STTC over CD, and what pushed it towards CD
  Measured findings
  Reference context (textbook / similar cases)
  Limitations and confidence

Begin.
