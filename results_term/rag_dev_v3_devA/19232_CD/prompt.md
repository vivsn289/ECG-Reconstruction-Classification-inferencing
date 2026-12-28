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
  Normal ECG (NORM): 0.08 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.01 (threshold 0.33) -> not called
  ST/T Change (STTC): 0.01 (threshold 0.34) -> not called
  Conduction Disturbance (CD): 0.92 (threshold 0.44) -> called POSITIVE
  Hypertrophy (HYP): 0.41 (threshold 0.30) -> called POSITIVE

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): CD (0.92), HYP (0.41).
Predicted class (highest calibrated probability): Conduction Disturbance (CD), 0.92.
Contrast class: Hypertrophy (HYP), 0.41 (the runner-up).
NOTE: both CD and HYP are called positive; the evidence describes what made CD score higher than HYP, not why HYP was rejected.

All attribution evidence below is evidence for CD over HYP, or for HYP over CD: it explains why CD scored above HYP. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(CD) − IG(HYP), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards CD over HYP; negative = towards HYP over CD. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: +0.051 (positive).
     Cells supporting CD over HYP (share >= 0.01): 3, summed share +0.079.
     Cells supporting HYP over CD (share <= -0.01): 2, summed share -0.023.

Supporting cells (top 5, towards CD over HYP):
  [E1] Lead V1, QRS complex: signed share +0.054 (pushed the model towards CD over HYP)
  [E2] Lead aVR, T wave: signed share +0.015 (pushed the model towards CD over HYP)
  [E3] Lead V5, QRS complex: signed share +0.010 (pushed the model towards CD over HYP)

Opposing cells (top 5, towards HYP over CD):
  [E4] Lead V2, QRS complex: signed share -0.012 (pushed the model towards HYP over CD)
  [E5] Lead V1, ST segment: signed share -0.011 (pushed the model towards HYP over CD)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 94 ms: normal (< 110 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 3.70 mV (criterion >= 3.5 mV: MET); Cornell voltage R(aVL) + Q/S(V3) = 0.46 mV (criterion > 2.8 mV for male: not met). Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) +0.098 mV (within thresholds); R 0.92 mV, Q/S 0.32 mV; T wave upright
[M3] Lead II: ST(J+60) +0.017 mV (within thresholds); R 1.18 mV, Q/S 0.15 mV; T wave upright
[M4] Lead III: ST(J+60) -0.080 mV (depressed); R 0.58 mV, Q/S 0.11 mV; T wave inverted
[M5] Lead aVR: ST(J+60) -0.062 mV (depressed); R 0.18 mV, Q/S 1.07 mV; T wave inverted
[M6] Lead aVL: ST(J+60) +0.091 mV (within thresholds); R 0.30 mV, Q/S 0.43 mV; T wave upright
[M7] Lead aVF: ST(J+60) -0.031 mV (within thresholds); R 0.82 mV, Q/S 0.12 mV; T wave flat UNCERTAIN
[M8] Lead V1: ST(J+60) +0.005 mV (within thresholds); R 0.59 mV, Q/S 0.80 mV; T wave inverted
[M9] Lead V2: ST(J+60) +0.318 mV (elevated; elevation threshold 0.20 mV); R 0.67 mV, Q/S 0.86 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.140 mV (within thresholds; elevation threshold 0.20 mV); R 1.51 mV, Q/S 0.16 mV; T wave upright
[M11] Lead V4: ST(J+60) +0.113 mV (elevated); R 2.49 mV, Q/S 0.16 mV; T wave upright
[M12] Lead V5: ST(J+60) +0.088 mV (within thresholds); R 2.90 mV, Q/S 0.29 mV; T wave upright
[M13] Lead V6: ST(J+60) +0.062 mV (within thresholds); R 2.50 mV, Q/S 0.29 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.51; topic NORM / QRS-duration)
     A normal QRS complex reflects rapid, coordinated depolarization of both ventricles through the intact His-Purkinje system and measures less than 120 milliseconds in duration. Morphology varies by lead but should lack notching, slurring, or fragmentation that would suggest delayed or aberrant conduction. Small septal Q waves under 40 milliseconds and under 25% of the following R-wave amplitude are a normal finding in leads I, aVL, V5, and V6, reflecting normal left-to-right septal activation. Any QRS widening beyond 120 milliseconds should raise suspicion for bundle branch block, ventricular pre-excitation, a paced rhythm, or a ventricular ectopic origin.

[T2] (similarity 0.46; topic MI / pathological-Q-wave)
     Pathological Q waves are wide, deep deflections at the onset of the QRS complex that indicate loss of viable myocardial electrical activity, most commonly from a completed myocardial infarction. To be considered pathological, a Q wave should be at least 40 milliseconds wide or at least 25% of the amplitude of the R-wave in the same lead, and it should appear in a distribution consistent with a coronary territory rather than an isolated lead. Pathological Q waves typically develop hours to days after the onset of a transmural infarction and, once established, usually persist indefinitely as a permanent marker of prior myocardial injury, even after the acute ST changes have resolved.

[T3] (similarity 0.46; topic CD / nonspecific-IVCD)
     Nonspecific intraventricular conduction delay describes QRS widening beyond 110 milliseconds that does not fit the classic morphological criteria for left or right bundle branch block, often reflecting diffuse rather than fascicle-specific conduction system disease. It can result from myocardial scarring, cardiomyopathy, electrolyte disturbance, or certain antiarrhythmic and other medications that slow cardiac conduction. Unlike true bundle branch block, the QRS morphology in nonspecific IVCD lacks a single dominant, recognizable pattern, and its clinical significance depends on the degree of widening and the presence of underlying structural heart disease, with marked widening associated with a worse overall cardiac prognosis.

[T4] (similarity 0.46; topic CD / WPW-pattern)
     Ventricular pre-excitation, seen in Wolff-Parkinson-White pattern, results from an accessory pathway that conducts the atrial impulse directly to the ventricle, bypassing the normal decremental delay of the AV node. This produces a short PR interval, a slurred initial upstroke of the QRS known as a delta wave, and a mildly widened QRS complex from the fusion of pre-excited and normally conducted depolarization. The pattern can mimic bundle branch block or even myocardial infarction depending on which ventricular region is pre-excited, and it predisposes affected individuals to re-entrant supraventricular tachyarrhythmias that use the accessory pathway as part of the re-entrant circuit.

[T5] (similarity 0.46; topic HYP / biventricular-hypertrophy)
     Biventricular hypertrophy can be difficult to detect on a standard ECG because the electrical forces from an enlarged right ventricle can partially cancel the more dominant forces from an enlarged left ventricle, sometimes producing a deceptively normal-appearing tracing despite significant hypertrophy of both chambers. Clues suggestive of biventricular hypertrophy include voltage criteria for left ventricular hypertrophy combined with right axis deviation or a prominent R-wave in V1 that would otherwise be unexpected, or large equiphasic QRS complexes in the mid-precordial leads, sometimes called the Katz-Wachtel phenomenon. Echocardiography remains the more sensitive and specific tool for confirming biventricular hypertrophy when it is suspected from these subtle ECG clues.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.99) training record 15818; true labels: CD; model predicted CD (0.90) contrasted with NORM; attribution summary: "CD (conduction disturbance) versus NORM (normal ECG). Towards CD over NORM: QRS complex in V1, III, V5. Towards NORM over CD: QRS complex in V2; ST segment in V2. Total net evidence positive."

[C2] (similarity 0.99) training record 10696; true labels: NORM; model predicted NORM (0.93) contrasted with CD; attribution summary: "NORM (normal ECG) versus CD (conduction disturbance). Towards NORM over CD: QRS complex in I, aVR, V2; T wave in aVR. Towards CD over NORM: QRS complex in V5. Total net evidence positive."

[C3] (similarity 0.98) training record 12635; true labels: HYP; model predicted NORM (0.54) contrasted with HYP; attribution summary: "NORM (normal ECG) versus HYP (hypertrophy). Towards NORM over HYP: T wave in V5, aVR; QRS complex in V1. Towards HYP over NORM: QRS complex in V5, V2. Total net evidence positive."

[C4] (similarity 0.98) training record 12689; true labels: NORM; model predicted NORM (0.64) contrasted with CD; attribution summary: "NORM (normal ECG) versus CD (conduction disturbance). Towards NORM over CD: QRS complex in V6, V2, V1. Towards CD over NORM: QRS complex in V3; T wave in V3. Total net evidence negative."

[C5] (similarity 0.98) training record 1319; true labels: CD, HYP; model predicted CD (0.78) contrasted with NORM; attribution summary: "CD (conduction disturbance) versus NORM (normal ECG). Towards CD over NORM: QRS complex in V5, V2, V1. Towards NORM over CD: PR segment in II, V4. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model scored Conduction Disturbance (CD) above Hypertrophy (HYP) (both are called positive). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "Called positive at the validation-tuned thresholds: CD (0.92), HYP (0.41)." "The attribution evidence (ΔIG) explains why CD scored above HYP." "Both CD and HYP are called positive; the evidence describes what made CD score higher than HYP, not why HYP was rejected."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin". Here CD, HYP are all called positive.
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards CD over HYP" (supporting cells) or "pushed the model towards HYP over CD" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for CD to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards CD over HYP, and what pushed it towards HYP
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
