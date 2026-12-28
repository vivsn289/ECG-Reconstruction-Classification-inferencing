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
- The model is multi-label: every class at or above its threshold is called positive. The contrast explains why one class scored above another; it never means a positive class was rejected.
- Reference material is used only where it bears directly on this record, with the link stated; otherwise it is left out.
- Write "the model" for the classifier, and plain clinical language for measurements. Be concise.

# USER

## BLOCK 1: PREDICTION [P1]

Calibrated probabilities (fitted on validation data; multi-label, they do not sum to 1), each with its own validation-tuned decision threshold:
  Normal ECG (NORM): 0.30 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.07 (threshold 0.33) -> not called
  ST/T Change (STTC): 0.01 (threshold 0.34) -> not called
  Conduction Disturbance (CD): 0.69 (threshold 0.44) -> called POSITIVE
  Hypertrophy (HYP): 0.04 (threshold 0.30) -> not called

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): CD (0.69).
Predicted class (highest calibrated probability): Conduction Disturbance (CD), 0.69.
Contrast class: Normal ECG (NORM), 0.30 (the runner-up).

All attribution evidence below is evidence for CD over NORM, or for NORM over CD: it explains why CD scored above NORM. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(CD) − IG(NORM), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards CD over NORM; negative = towards NORM over CD. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: +0.016 (positive).
     Cells supporting CD over NORM (share >= 0.01): 6, summed share +0.132.
     Cells supporting NORM over CD (share <= -0.01): 4, summed share -0.085.

Supporting cells (top 5, towards CD over NORM):
  [E1] Lead aVF, QRS complex: signed share +0.035 (pushed the model towards CD over NORM)
  [E2] Lead III, QRS complex: signed share +0.030 (pushed the model towards CD over NORM)
  [E3] Lead aVL, QRS complex: signed share +0.025 (pushed the model towards CD over NORM)
  [E4] Lead V6, ST segment: signed share +0.020 (pushed the model towards CD over NORM)
  [E5] Lead aVL, undelineated samples (no wave label) [NOT a waveform segment: do not name a wave for it]: signed share +0.012 (pushed the model towards CD over NORM)

Opposing cells (top 5, towards NORM over CD):
  [E6] Lead aVR, QRS complex: signed share -0.027 (pushed the model towards NORM over CD)
  [E7] Lead V3, QRS complex: signed share -0.027 (pushed the model towards NORM over CD)
  [E8] Lead V1, QRS complex: signed share -0.018 (pushed the model towards NORM over CD)
  [E9] Lead I, QRS complex: signed share -0.013 (pushed the model towards NORM over CD)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 86 ms: normal (< 110 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 1.94 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + Q/S(V3) = 2.95 mV (criterion > 2.8 mV for male: MET). Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) +0.002 mV (within thresholds); R 0.93 mV, Q/S 0.16 mV; T wave upright
[M3] Lead II: ST(J+60) +0.048 mV (within thresholds); R 0.34 mV, Q/S 0.41 mV; T wave upright
[M4] Lead III: ST(J+60) +0.044 mV (within thresholds); R 0.23 mV, Q/S 1.11 mV; T wave flat UNCERTAIN
[M5] Lead aVR: ST(J+60) -0.026 mV (within thresholds); R 0.06 mV, Q/S 0.56 mV; T wave inverted
[M6] Lead aVL: ST(J+60) -0.021 mV (within thresholds); R 1.01 mV, Q/S 0.19 mV; T wave upright
[M7] Lead aVF: ST(J+60) +0.046 mV (within thresholds); R 0.17 mV, Q/S 0.67 mV; T wave upright
[M8] Lead V1: ST(J+60) +0.073 mV (within thresholds); R 0.20 mV, Q/S 1.22 mV; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) +0.195 mV (within thresholds; elevation threshold 0.20 mV); R 0.30 mV, Q/S 2.07 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.128 mV (within thresholds; elevation threshold 0.20 mV); R 0.35 mV, Q/S 1.94 mV; T wave upright
[M11] Lead V4: ST(J+60) +0.073 mV (within thresholds); R 0.66 mV, Q/S 1.49 mV; T wave upright
[M12] Lead V5: ST(J+60) +0.046 mV (within thresholds); R 0.71 mV, Q/S 0.67 mV; T wave upright
[M13] Lead V6: ST(J+60) +0.015 mV (within thresholds); R 0.38 mV, Q/S 0.22 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.55; topic NORM / QRS-duration)
     A normal QRS complex reflects rapid, coordinated depolarization of both ventricles through the intact His-Purkinje system and measures less than 120 milliseconds in duration. Morphology varies by lead but should lack notching, slurring, or fragmentation that would suggest delayed or aberrant conduction. Small septal Q waves under 40 milliseconds and under 25% of the following R-wave amplitude are a normal finding in leads I, aVL, V5, and V6, reflecting normal left-to-right septal activation. Any QRS widening beyond 120 milliseconds should raise suspicion for bundle branch block, ventricular pre-excitation, a paced rhythm, or a ventricular ectopic origin.

[T2] (similarity 0.54; topic CD / nonspecific-IVCD)
     Nonspecific intraventricular conduction delay describes QRS widening beyond 110 milliseconds that does not fit the classic morphological criteria for left or right bundle branch block, often reflecting diffuse rather than fascicle-specific conduction system disease. It can result from myocardial scarring, cardiomyopathy, electrolyte disturbance, or certain antiarrhythmic and other medications that slow cardiac conduction. Unlike true bundle branch block, the QRS morphology in nonspecific IVCD lacks a single dominant, recognizable pattern, and its clinical significance depends on the degree of widening and the presence of underlying structural heart disease, with marked widening associated with a worse overall cardiac prognosis.

[T3] (similarity 0.54; topic NORM / sinus-rhythm)
     Normal sinus rhythm is defined by a regular rhythm originating from the sinoatrial node, with a rate between 60 and 100 beats per minute in adults. Every QRS complex is preceded by an upright P-wave in lead II, and the P-P and R-R intervals are constant with only minor beat-to-beat variation. The PR interval falls within 120 to 200 milliseconds, and the QRS complex is narrow, generally under 120 milliseconds. This is the baseline rhythm against which all arrhythmias and conduction disturbances are compared, and its absence in any of these criteria should prompt consideration of an alternative rhythm.

[T4] (similarity 0.53; topic NORM / PR-interval)
     The PR interval, measured from the onset of the P-wave to the onset of the QRS complex, represents the time taken for the impulse to travel from the sinoatrial node through the atria, AV node, and His-Purkinje system to the ventricles. A normal PR interval ranges from 120 to 200 milliseconds. Intervals shorter than this suggest an accessory pathway bypassing the AV node's normal decremental conduction, while intervals longer than 200 milliseconds indicate first-degree AV block. The PR interval should remain constant from beat to beat in normal conduction, with any progressive lengthening or intermittent dropped beats pointing toward higher-grade AV conduction disease.

[T5] (similarity 0.51; topic HYP / biventricular-hypertrophy)
     Biventricular hypertrophy can be difficult to detect on a standard ECG because the electrical forces from an enlarged right ventricle can partially cancel the more dominant forces from an enlarged left ventricle, sometimes producing a deceptively normal-appearing tracing despite significant hypertrophy of both chambers. Clues suggestive of biventricular hypertrophy include voltage criteria for left ventricular hypertrophy combined with right axis deviation or a prominent R-wave in V1 that would otherwise be unexpected, or large equiphasic QRS complexes in the mid-precordial leads, sometimes called the Katz-Wachtel phenomenon. Echocardiography remains the more sensitive and specific tool for confirming biventricular hypertrophy when it is suspected from these subtle ECG clues.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.99) training record 18320; true labels: MI; model predicted MI (0.68) contrasted with NORM; attribution summary: "MI (myocardial infarction) versus NORM (normal ECG). Towards MI over NORM: QRS complex in V3, III, aVL, V1, I. Towards NORM over MI: QRS complex in aVR; undelineated samples in aVR; PR segment in V6; ST segment in V5. Total net evidence negative."

[C2] (similarity 0.99) training record 8381; true labels: CD; model predicted CD (0.51) contrasted with NORM; attribution summary: "CD (conduction disturbance) versus NORM (normal ECG). Towards CD over NORM: QRS complex in aVL, I, III, aVF; ST segment in V2. Towards NORM over CD: QRS complex in aVR, V1, V5; undelineated samples in V2. Total net evidence negative."

[C3] (similarity 0.99) training record 733; true labels: CD; model predicted CD (0.77) contrasted with STTC; attribution summary: "CD (conduction disturbance) versus STTC (ST/T change). Towards CD over STTC: QRS complex in aVF, V5, aVL, II, aVR. Towards STTC over CD: QRS complex in V1; ST segment in aVR, II; undelineated samples in V2. Total net evidence positive."

[C4] (similarity 0.99) training record 5477; true labels: NORM; model predicted NORM (0.72) contrasted with CD; attribution summary: "NORM (normal ECG) versus CD (conduction disturbance). Towards NORM over CD: QRS complex in V6, I, aVR, V5. Towards CD over NORM: QRS complex in aVF, V3, aVL, III; undelineated samples in V3. Total net evidence positive."

[C5] (similarity 0.99) training record 246; true labels: NORM; model predicted NORM (0.98) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V2, V5, II; undelineated samples in III; PR segment in aVR. Towards MI over NORM: QRS complex in III, aVF, V3, aVL. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model scored Conduction Disturbance (CD) above Normal ECG (NORM). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "Called positive at the validation-tuned thresholds: CD (0.69)." "The attribution evidence (ΔIG) explains why CD scored above NORM."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin".
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards CD over NORM" (supporting cells) or "pushed the model towards NORM over CD" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for CD to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards CD over NORM, and what pushed it towards NORM
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
