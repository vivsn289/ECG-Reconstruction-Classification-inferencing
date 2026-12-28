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
  Normal ECG (NORM): 0.18 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.01 (threshold 0.33) -> not called
  ST/T Change (STTC): 0.81 (threshold 0.34) -> called POSITIVE
  Conduction Disturbance (CD): 0.03 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.09 (threshold 0.30) -> not called

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): STTC (0.81).
Predicted class (highest calibrated probability): ST/T Change (STTC), 0.81.
Contrast class: Normal ECG (NORM), 0.18 (the runner-up).

All attribution evidence below is evidence for STTC over NORM, or for NORM over STTC: it explains why STTC scored above NORM. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(STTC) − IG(NORM), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards STTC over NORM; negative = towards NORM over STTC. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: -0.032 (NEGATIVE).
     Cells supporting STTC over NORM (share >= 0.01): 3, summed share +0.044.
     Cells supporting NORM over STTC (share <= -0.01): 2, summed share -0.040.
     Warnings: the record's total net ΔIG is negative: relative to a flat baseline, most attribution points towards the contrast class.

Supporting cells (top 5, towards STTC over NORM):
  [E1] Lead aVF, QRS complex: signed share +0.021 (pushed the model towards STTC over NORM)
  [E2] Lead V2, QRS complex: signed share +0.012 (pushed the model towards STTC over NORM)
  [E3] Lead V3, T wave: signed share +0.010 (pushed the model towards STTC over NORM)

Opposing cells (top 5, towards NORM over STTC):
  [E4] Lead V4, QRS complex: signed share -0.022 (pushed the model towards NORM over STTC)
  [E5] Lead V1, QRS complex: signed share -0.019 (pushed the model towards NORM over STTC)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 75 ms: normal (< 110 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 2.94 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + Q/S(V3) = 0.37 mV (criterion > 2.0 mV for female: not met). Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) +0.017 mV (within thresholds); R 0.54 mV, Q/S 0.04 mV; T wave upright
[M3] Lead II: ST(J+60) -0.036 mV (within thresholds); R 1.65 mV, Q/S 0.10 mV; T wave upright
[M4] Lead III: ST(J+60) -0.041 mV (within thresholds); R 1.20 mV, Q/S 0.15 mV; T wave inverted
[M5] Lead aVR: ST(J+60) +0.000 mV (within thresholds); R 0.04 mV, Q/S 1.06 mV; T wave inverted
[M6] Lead aVL: ST(J+60) +0.029 mV (within thresholds); R 0.15 mV, Q/S 0.38 mV; T wave upright
[M7] Lead aVF: ST(J+60) -0.034 mV (within thresholds); R 1.42 mV, Q/S 0.12 mV; T wave upright
[M8] Lead V1: ST(J+60) +0.030 mV (within thresholds); R 0.20 mV, Q/S 1.20 mV; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) +0.091 mV (within thresholds; elevation threshold 0.15 mV); R 0.80 mV, Q/S 1.52 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.041 mV (within thresholds; elevation threshold 0.15 mV); R 0.87 mV, Q/S 0.22 mV; T wave upright
[M11] Lead V4: ST(J+60) -0.042 mV (within thresholds); R 2.19 mV, Q/S 0.11 mV; T wave upright
[M12] Lead V5: ST(J+60) -0.053 mV (depressed); R 1.74 mV, Q/S 0.08 mV; T wave upright
[M13] Lead V6: ST(J+60) -0.041 mV (within thresholds); R 1.40 mV, Q/S 0.10 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.59; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T2] (similarity 0.57; topic STTC / nonspecific-change)
     Nonspecific ST-T wave abnormality is a broad diagnostic category applied when ST segment or T-wave changes are present but do not fit a recognizable pattern of ischemia, infarction, hypertrophy, conduction disease, or a known metabolic or drug effect. It is one of the most frequently reported findings on automated and manual ECG interpretation and, while common, carries relatively low specificity on its own. The clinical significance of a nonspecific ST-T abnormality depends heavily on context, including the patient's symptoms, risk factors, and whether the finding is new or unchanged compared to prior electrocardiograms, since an isolated finding without correlating history is rarely actionable by itself.

[T3] (similarity 0.54; topic HYP / LVH-strain-vs-ischemia)
     The repolarization changes associated with left ventricular hypertrophy strain can closely resemble ischemic ST-T changes, and distinguishing the two relies on morphology, distribution, and clinical context rather than any single definitive feature. LVH strain typically shows a gradually downsloping ST segment merging asymmetrically into an inverted T-wave in the leads with the tallest R-waves, often described as a reverse checkmark or scooped appearance, and it is generally accompanied by voltage criteria for LVH. Acute ischemic change, by contrast, is more often accompanied by patient symptoms, evolves on serial tracings, and may show reciprocal changes not expected with strain pattern, though in ambiguous cases troponin testing and prior ECGs for comparison are often necessary to differentiate the two.

[T4] (similarity 0.54; topic NORM / QRS-duration)
     A normal QRS complex reflects rapid, coordinated depolarization of both ventricles through the intact His-Purkinje system and measures less than 120 milliseconds in duration. Morphology varies by lead but should lack notching, slurring, or fragmentation that would suggest delayed or aberrant conduction. Small septal Q waves under 40 milliseconds and under 25% of the following R-wave amplitude are a normal finding in leads I, aVL, V5, and V6, reflecting normal left-to-right septal activation. Any QRS widening beyond 120 milliseconds should raise suspicion for bundle branch block, ventricular pre-excitation, a paced rhythm, or a ventricular ectopic origin.

[T5] (similarity 0.53; topic MI / temporal-evolution)
     The electrocardiographic appearance of myocardial infarction evolves in a predictable sequence over hours to weeks. In the hyperacute phase, minutes after occlusion, T-waves become tall and peaked. Within the first hours, ST segment elevation develops and progressively increases. Over the following hours to a day or two, R-wave amplitude diminishes and pathological Q waves begin to form as the ST elevation gradually resolves. In the subsequent days to weeks, T-waves invert and the ST segment returns toward baseline. By the chronic phase, weeks to months later, Q waves typically persist as a permanent marker while the ST segment and T-wave often normalize. Recognizing which stage a tracing represents helps estimate how long ago the infarction occurred.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.98) training record 12243; true labels: NORM; model predicted NORM (0.94) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V2, II, V5; T wave in aVR, V3. Towards MI over NORM: QRS complex in V4. Total net evidence positive."

[C2] (similarity 0.98) training record 18853; true labels: CD, NORM; model predicted CD (0.86) contrasted with NORM; attribution summary: "CD (conduction disturbance) versus NORM (normal ECG). Towards CD over NORM: QRS complex in V1, V3, aVF, V4, V5. Towards NORM over CD: QRS complex in I. Total net evidence positive."

[C3] (similarity 0.98) training record 19979; true labels: NORM; model predicted NORM (0.94) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in aVR, V2, V3; T wave in aVR. Towards MI over NORM: QRS complex in V1. Total net evidence positive."

[C4] (similarity 0.98) training record 11188; true labels: NORM; model predicted NORM (0.84) contrasted with HYP; attribution summary: "NORM (normal ECG) versus HYP (hypertrophy). Towards NORM over HYP: QRS complex in V3; T wave in aVR, V5. Towards HYP over NORM: QRS complex in I. Total net evidence positive."

[C5] (similarity 0.98) training record 20880; true labels: STTC; model predicted STTC (0.74) contrasted with NORM; attribution summary: "STTC (ST/T change) versus NORM (normal ECG). Towards STTC over NORM: QRS complex in V2, III. Towards NORM over STTC: QRS complex in V5, V6, V4. Total net evidence negative."

## YOUR TASK

Write a short explanation of why the model scored ST/T Change (STTC) above Normal ECG (NORM). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "Called positive at the validation-tuned thresholds: STTC (0.81)." "The attribution evidence (ΔIG) explains why STTC scored above NORM."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin".
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards STTC over NORM" (supporting cells) or "pushed the model towards NORM over STTC" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for STTC to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.
11. THIS RECORD: the total net ΔIG is -0.032 and 3 cell(s) support STTC [E0]. Say so explicitly, early: the evidence is described relative to a flat baseline, and the regions listed mainly argue for NORM, not for STTC. Do not invent supporting evidence to fill the gap.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards STTC over NORM, and what pushed it towards NORM
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
