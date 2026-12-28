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
  Normal ECG (NORM): 0.03 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.08 (threshold 0.33) -> not called
  ST/T Change (STTC): 0.91 (threshold 0.34) -> called POSITIVE
  Conduction Disturbance (CD): 0.08 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.31 (threshold 0.30) -> called POSITIVE

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): STTC (0.91), HYP (0.31).
Predicted class (highest calibrated probability): ST/T Change (STTC), 0.91.
Contrast class: Hypertrophy (HYP), 0.31 (the runner-up).
NOTE: both STTC and HYP are called positive; the evidence describes what made STTC score higher than HYP, not why HYP was rejected.

All attribution evidence below is evidence for STTC over HYP, or for HYP over STTC: it explains why STTC scored above HYP. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(STTC) − IG(HYP), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards STTC over HYP; negative = towards HYP over STTC. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: -0.076 (NEGATIVE).
     Cells supporting STTC over HYP (share >= 0.01): 2, summed share +0.024.
     Cells supporting HYP over STTC (share <= -0.01): 2, summed share -0.061.
     Warnings: the record's total net ΔIG is negative: relative to a flat baseline, most attribution points towards the contrast class.

Supporting cells (top 5, towards STTC over HYP):
  [E1] Lead V2, QRS complex: signed share +0.013 (pushed the model towards STTC over HYP)
  [E2] Lead V3, QRS complex: signed share +0.011 (pushed the model towards STTC over HYP)

Opposing cells (top 5, towards HYP over STTC):
  [E3] Lead V5, QRS complex: signed share -0.033 (pushed the model towards HYP over STTC)
  [E4] Lead V4, QRS complex: signed share -0.028 (pushed the model towards HYP over STTC)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 84 ms: normal (< 110 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 2.86 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + Q/S(V3) = 1.27 mV (criterion > 2.0 mV for female: not met). Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.001 mV (within thresholds); R 0.37 mV, Q/S 0.11 mV; T wave flat UNCERTAIN
[M3] Lead II: ST(J+60) -0.035 mV (within thresholds); R 0.66 mV, Q/S 0.06 mV; T wave upright
[M4] Lead III: ST(J+60) -0.041 mV (within thresholds); R 0.40 mV, Q/S 0.07 mV; T wave upright
[M5] Lead aVR: ST(J+60) +0.014 mV (within thresholds); R 0.06 mV, Q/S 0.50 mV; T wave inverted
[M6] Lead aVL: ST(J+60) +0.021 mV (within thresholds); R 0.06 mV, Q/S 0.14 mV; T wave flat UNCERTAIN
[M7] Lead aVF: ST(J+60) -0.038 mV (within thresholds); R 0.52 mV, Q/S 0.06 mV; T wave upright
[M8] Lead V1: ST(J+60) +0.087 mV (within thresholds); R 0.28 mV, Q/S 0.61 mV; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) +0.122 mV (within thresholds; elevation threshold 0.15 mV); R 0.62 mV, Q/S 1.27 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.103 mV (within thresholds; elevation threshold 0.15 mV); R 0.88 mV, Q/S 1.21 mV; T wave upright
[M11] Lead V4: ST(J+60) -0.024 mV (within thresholds); R 1.78 mV, Q/S 0.67 mV; T wave upright
[M12] Lead V5: ST(J+60) -0.111 mV (depressed); R 2.26 mV, Q/S 0.38 mV; T wave inverted
[M13] Lead V6: ST(J+60) -0.080 mV (depressed); R 1.61 mV, Q/S 0.13 mV; T wave flat UNCERTAIN

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.39; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T2] (similarity 0.39; topic STTC / electrolyte-effect)
     Electrolyte disturbances can produce a range of nonspecific ST-T wave changes that mimic other pathology. Hypokalemia classically flattens T-waves and prominent U-waves, sometimes with mild ST depression, while hyperkalemia produces tall, narrow, peaked T-waves that can be mistaken for the hyperacute T-waves of early infarction. Hypocalcemia prolongs the ST segment and QT interval without necessarily altering T-wave morphology, while hypercalcemia shortens the QT interval. Because these changes are diffuse rather than localized to a coronary territory and typically resolve with correction of the underlying electrolyte abnormality, they should be considered whenever ST-T changes seem out of proportion to the clinical picture.

[T3] (similarity 0.37; topic HYP / LVH-strain-vs-ischemia)
     The repolarization changes associated with left ventricular hypertrophy strain can closely resemble ischemic ST-T changes, and distinguishing the two relies on morphology, distribution, and clinical context rather than any single definitive feature. LVH strain typically shows a gradually downsloping ST segment merging asymmetrically into an inverted T-wave in the leads with the tallest R-waves, often described as a reverse checkmark or scooped appearance, and it is generally accompanied by voltage criteria for LVH. Acute ischemic change, by contrast, is more often accompanied by patient symptoms, evolves on serial tracings, and may show reciprocal changes not expected with strain pattern, though in ambiguous cases troponin testing and prior ECGs for comparison are often necessary to differentiate the two.

[T4] (similarity 0.36; topic NORM / QT-interval)
     The QT interval, measured from the onset of the QRS complex to the end of the T-wave, varies with heart rate and is therefore usually reported as a rate-corrected value, most commonly using Bazett's formula. A normal corrected QT interval is generally under 440 milliseconds in men and under 460 milliseconds in women. Prolongation can be congenital or acquired, the latter commonly drug-induced or related to electrolyte disturbances such as hypokalemia or hypomagnesemia, and predisposes to torsades de pointes. A shortened QT interval is less common but is associated with hypercalcemia and certain inherited channelopathies.

[T5] (similarity 0.36; topic NORM / QRS-duration)
     A normal QRS complex reflects rapid, coordinated depolarization of both ventricles through the intact His-Purkinje system and measures less than 120 milliseconds in duration. Morphology varies by lead but should lack notching, slurring, or fragmentation that would suggest delayed or aberrant conduction. Small septal Q waves under 40 milliseconds and under 25% of the following R-wave amplitude are a normal finding in leads I, aVL, V5, and V6, reflecting normal left-to-right septal activation. Any QRS widening beyond 120 milliseconds should raise suspicion for bundle branch block, ventricular pre-excitation, a paced rhythm, or a ventricular ectopic origin.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.99) training record 18769; true labels: CD, HYP; model predicted CD (0.93) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: QRS complex in V2, V1. Towards HYP over CD: QRS complex in V4, III. Total net evidence positive."

[C2] (similarity 0.99) training record 16408; true labels: CD, STTC; model predicted STTC (0.76) contrasted with HYP; attribution summary: "STTC (ST/T change) versus HYP (hypertrophy). Towards STTC over HYP: QRS complex in V1. Towards HYP over STTC: QRS complex in V5, V4; TP segment (baseline between beats) in V3. Total net evidence negative."

[C3] (similarity 0.98) training record 2275; true labels: HYP, STTC; model predicted STTC (0.93) contrasted with HYP; attribution summary: "STTC (ST/T change) versus HYP (hypertrophy). Towards STTC over HYP: QRS complex in V2. Towards HYP over STTC: QRS complex in V5, V4, V6, V3. Total net evidence negative."

[C4] (similarity 0.98) training record 20077; true labels: CD, MI, STTC; model predicted CD (0.92) contrasted with STTC; attribution summary: "CD (conduction disturbance) versus STTC (ST/T change). Towards CD over STTC: QRS complex in V1, V5, V2. Total net evidence positive."

[C5] (similarity 0.98) training record 18870; true labels: CD; model predicted CD (0.69) contrasted with STTC; attribution summary: "CD (conduction disturbance) versus STTC (ST/T change). Towards CD over STTC: QRS complex in V3, V2, V5, V4. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model scored ST/T Change (STTC) above Hypertrophy (HYP) (both are called positive). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "Called positive at the validation-tuned thresholds: STTC (0.91), HYP (0.31)." "The attribution evidence (ΔIG) explains why STTC scored above HYP." "Both STTC and HYP are called positive; the evidence describes what made STTC score higher than HYP, not why HYP was rejected."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin". Here STTC, HYP are all called positive.
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards STTC over HYP" (supporting cells) or "pushed the model towards HYP over STTC" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for STTC to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.
11. THIS RECORD: the total net ΔIG is -0.076 and 2 cell(s) support STTC [E0]. Say so explicitly, early: the evidence is described relative to a flat baseline, and the regions listed mainly argue for HYP, not for STTC. Do not invent supporting evidence to fill the gap.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards STTC over HYP, and what pushed it towards HYP
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
