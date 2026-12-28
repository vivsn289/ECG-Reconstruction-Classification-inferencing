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
  Myocardial Infarction (MI): 0.52 (threshold 0.33) -> called POSITIVE
  ST/T Change (STTC): 0.03 (threshold 0.34) -> not called
  Conduction Disturbance (CD): 0.98 (threshold 0.44) -> called POSITIVE
  Hypertrophy (HYP): 0.58 (threshold 0.30) -> called POSITIVE

Predicted class (highest calibrated probability): Conduction Disturbance (CD), 0.98.
Contrast class: Hypertrophy (HYP), 0.58 (the runner-up).

All attribution evidence below is evidence for CD over HYP, or for HYP over CD. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(CD) − IG(HYP), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards CD over HYP; negative = towards HYP over CD. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: +0.045 (positive).
     Cells supporting CD over HYP (share >= 0.01): 3, summed share +0.060.
     Cells supporting HYP over CD (share <= -0.01): 2, summed share -0.030.

Supporting cells (top 5, towards CD over HYP):
  [E1] Lead V6, ST segment: signed share +0.033 (pushed the model towards CD over HYP)
  [E2] Lead V6, undelineated samples (no wave label) [NOT a waveform segment: do not name a wave for it]: signed share +0.014 (pushed the model towards CD over HYP)
  [E3] Lead V4, ST segment: signed share +0.014 (pushed the model towards CD over HYP)

Opposing cells (top 5, towards HYP over CD):
  [E4] Lead I, QRS complex: signed share -0.018 (pushed the model towards HYP over CD)
  [E5] Lead V1, ST segment: signed share -0.012 (pushed the model towards HYP over CD)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. Values marked UNCERTAIN come from less reliable delineation.

[M1] Record level: QRS duration 70 ms: normal (< 110 ms); Sokolow-Lyon voltage S(V1) + max R(V5, V6) = 0.36 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + S(V3) = 0.57 mV (criterion > 2.0 mV for female: not met). Notes: QRS duration and boundaries come from lead II and are the same for all leads; at 100 Hz they are resolved to 10 ms. In genuinely wide QRS the delineated QRS is often shorter than the true QRS (boundaries capped at R +/- 120 ms), so a wide QRS can be underestimated and terminal S waves cut. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.02 mV (within thresholds); R 0.35 mV, S 0.33 mV; T wave upright
[M3] Lead II: ST(J+60) +0.02 mV (within thresholds); R 0.12 mV, S 0.32 mV; T wave upright
[M4] Lead III: ST(J+60) +0.05 mV (within thresholds); R 0.09 mV, S 0.00 mV; T wave inverted
[M5] Lead aVR: ST(J+60) +0.00 mV (within thresholds); R 0.27 mV, S 0.00 mV; T wave inverted
[M6] Lead aVL: ST(J+60) -0.05 mV (within thresholds); R 0.36 mV, S 0.22 mV; T wave upright
[M7] Lead aVF: ST(J+60) +0.04 mV (within thresholds); R 0.04 mV, S 0.34 mV; T wave flat
[M8] Lead V1: ST(J+60) +0.04 mV (within thresholds); R 0.45 mV, S 0.00 mV; T wave inverted
[M9] Lead V2: ST(J+60) -0.01 mV (within thresholds; elevation threshold 0.15 mV); R 0.16 mV, S 0.01 mV; T wave upright
[M10] Lead V3: ST(J+60) -0.00 mV (within thresholds; elevation threshold 0.15 mV); R 0.22 mV, S 0.21 mV; T wave upright
[M11] Lead V4: ST(J+60) +0.01 mV (within thresholds); R 0.37 mV, S 0.48 mV; T wave upright
[M12] Lead V5: ST(J+60) +0.02 mV (within thresholds); R 0.23 mV, S 0.44 mV; T wave upright
[M13] Lead V6: ST(J+60) -0.01 mV (within thresholds); R 0.36 mV, S 0.32 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.49; topic CD / nonspecific-IVCD)
     Nonspecific intraventricular conduction delay describes QRS widening beyond 110 milliseconds that does not fit the classic morphological criteria for left or right bundle branch block, often reflecting diffuse rather than fascicle-specific conduction system disease. It can result from myocardial scarring, cardiomyopathy, electrolyte disturbance, or certain antiarrhythmic and other medications that slow cardiac conduction. Unlike true bundle branch block, the QRS morphology in nonspecific IVCD lacks a single dominant, recognizable pattern, and its clinical significance depends on the degree of widening and the presence of underlying structural heart disease, with marked widening associated with a worse overall cardiac prognosis.

[T2] (similarity 0.46; topic NORM / QRS-duration)
     A normal QRS complex reflects rapid, coordinated depolarization of both ventricles through the intact His-Purkinje system and measures less than 120 milliseconds in duration. Morphology varies by lead but should lack notching, slurring, or fragmentation that would suggest delayed or aberrant conduction. Small septal Q waves under 40 milliseconds and under 25% of the following R-wave amplitude are a normal finding in leads I, aVL, V5, and V6, reflecting normal left-to-right septal activation. Any QRS widening beyond 120 milliseconds should raise suspicion for bundle branch block, ventricular pre-excitation, a paced rhythm, or a ventricular ectopic origin.

[T3] (similarity 0.43; topic CD / first-degree-AV-block)
     First-degree atrioventricular block is defined by a prolonged PR interval, greater than 200 milliseconds, that remains constant from beat to beat, reflecting delayed but ultimately preserved conduction through the AV node or His-Purkinje system. Every P-wave is still followed by a QRS complex, distinguishing it from higher-grade block where some or all impulses fail to conduct. First-degree block is usually asymptomatic and often an incidental finding, though marked prolongation can occasionally cause a pacemaker-syndrome-like presentation from loss of AV synchrony, and its presence can sometimes herald progression to more advanced conduction disease over time, particularly when due to structural or degenerative conduction system disease.

[T4] (similarity 0.43; topic HYP / biventricular-hypertrophy)
     Biventricular hypertrophy can be difficult to detect on a standard ECG because the electrical forces from an enlarged right ventricle can partially cancel the more dominant forces from an enlarged left ventricle, sometimes producing a deceptively normal-appearing tracing despite significant hypertrophy of both chambers. Clues suggestive of biventricular hypertrophy include voltage criteria for left ventricular hypertrophy combined with right axis deviation or a prominent R-wave in V1 that would otherwise be unexpected, or large equiphasic QRS complexes in the mid-precordial leads, sometimes called the Katz-Wachtel phenomenon. Echocardiography remains the more sensitive and specific tool for confirming biventricular hypertrophy when it is suspected from these subtle ECG clues.

[T5] (similarity 0.42; topic NORM / PR-interval)
     The PR interval, measured from the onset of the P-wave to the onset of the QRS complex, represents the time taken for the impulse to travel from the sinoatrial node through the atria, AV node, and His-Purkinje system to the ventricles. A normal PR interval ranges from 120 to 200 milliseconds. Intervals shorter than this suggest an accessory pathway bypassing the AV node's normal decremental conduction, while intervals longer than 200 milliseconds indicate first-degree AV block. The PR interval should remain constant from beat to beat in normal conduction, with any progressive lengthening or intermittent dropped beats pointing toward higher-grade AV conduction disease.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.98) training record 20641; true labels: CD; model predicted CD (0.99) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: QRS complex in V1; ST segment in V6. Towards HYP over CD: undelineated samples in V1; ST segment in I. Total net evidence positive."

[C2] (similarity 0.98) training record 9122; true labels: CD; model predicted CD (0.98) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: undelineated samples in V2; ST segment in V3, V6, V2. Towards HYP over CD: QRS complex in V3; ST segment in I. Total net evidence positive."

[C3] (similarity 0.97) training record 12070; true labels: HYP; model predicted CD (0.42) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: QRS complex in V6, V2, V4; ST segment in V3; undelineated samples in V6. Towards HYP over CD: ST segment in V6, V2; QRS complex in V3. Total net evidence positive."

[C4] (similarity 0.97) training record 18146; true labels: CD, HYP; model predicted CD (0.99) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: undelineated samples in V6, V5, aVR; QRS complex in V3, V4. Towards HYP over CD: ST segment in V1. Total net evidence positive."

[C5] (similarity 0.97) training record 6282; true labels: CD; model predicted CD (0.98) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: QRS complex in V6, V1, V5, V4. Towards HYP over CD: ST segment in V1, I; undelineated samples in V4. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model predicted Conduction Disturbance (CD) rather than Hypertrophy (HYP). Rules:

1. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
2. Describe attribution evidence (E tags) only as "pushed the model towards CD over HYP" (supporting cells) or "pushed the model towards HYP over CD" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
3. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
4. Never attribute the decision for CD to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
5. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
6. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
7. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.

Structure (plain text, short headings, one claim per sentence):
  Summary (1-2 sentences)
  Attribution evidence: what pushed the model towards CD over HYP, and what pushed it towards HYP
  Measured findings
  Reference context (textbook / similar cases)
  Limitations and confidence

Begin.
