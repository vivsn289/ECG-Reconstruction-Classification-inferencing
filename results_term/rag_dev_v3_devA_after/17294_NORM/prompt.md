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
  Normal ECG (NORM): 0.40 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.30 (threshold 0.33) -> not called
  ST/T Change (STTC): 0.25 (threshold 0.34) -> not called
  Conduction Disturbance (CD): 0.08 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.01 (threshold 0.30) -> not called

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): none (no class reaches its threshold).
Predicted class (highest calibrated probability): Normal ECG (NORM), 0.40 (NOT called positive: below its threshold).
Contrast class: Myocardial Infarction (MI), 0.30 (the runner-up).

All attribution evidence below is evidence for NORM over MI, or for MI over NORM: it explains why NORM scored above MI. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(NORM) − IG(MI), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards NORM over MI; negative = towards MI over NORM. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: +0.023 (positive).
     Cells supporting NORM over MI (share >= 0.01): 5, summed share +0.133.
     Cells supporting MI over NORM (share <= -0.01): 6, summed share -0.153.

Supporting cells (top 5, towards NORM over MI):
  [E1] Lead aVR, QRS complex: signed share +0.048 (pushed the model towards NORM over MI)
  [E2] Lead II, QRS complex: signed share +0.041 (pushed the model towards NORM over MI)
  [E3] Lead aVF, QRS complex: signed share +0.017 (pushed the model towards NORM over MI)
  [E4] Lead V6, QRS complex: signed share +0.016 (pushed the model towards NORM over MI)
  [E5] Lead V2, undelineated samples (no wave label) [NOT a waveform segment: do not name a wave for it]: signed share +0.011 (pushed the model towards NORM over MI)

Opposing cells (top 5, towards MI over NORM):
  [E6] Lead V4, QRS complex: signed share -0.042 (pushed the model towards MI over NORM)
  [E7] Lead V3, QRS complex: signed share -0.038 (pushed the model towards MI over NORM)
  [E8] Lead V2, QRS complex: signed share -0.032 (pushed the model towards MI over NORM)
  [E9] Lead aVL, QRS complex: signed share -0.021 (pushed the model towards MI over NORM)
  [E10] Lead III, QRS complex: signed share -0.011 (pushed the model towards MI over NORM)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 88 ms: normal (< 110 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 1.36 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + Q/S(V3) = 1.59 mV (criterion > 2.0 mV for female: not met). Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.051 mV (depressed); R 0.76 mV, Q/S 0.07 mV; T wave upright
[M3] Lead II: ST(J+60) +0.019 mV (within thresholds); R 0.71 mV, Q/S 0.00 mV; T wave upright
[M4] Lead III: ST(J+60) +0.085 mV (within thresholds); R 0.10 mV, Q/S 0.23 mV; T wave upright
[M5] Lead aVR: ST(J+60) +0.018 mV (within thresholds); R 0.02 mV, Q/S 0.72 mV; T wave inverted
[M6] Lead aVL: ST(J+60) -0.068 mV (depressed); R 0.44 mV, Q/S 0.07 mV; T wave flat UNCERTAIN
[M7] Lead aVF: ST(J+60) +0.051 mV (within thresholds); R 0.33 mV, Q/S 0.05 mV; T wave upright
[M8] Lead V1: ST(J+60) +0.099 mV (within thresholds); R 0.13 mV, Q/S 0.75 mV; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) +0.109 mV (within thresholds; elevation threshold 0.15 mV); R 0.65 mV, Q/S 1.49 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.079 mV (within thresholds; elevation threshold 0.15 mV); R 0.89 mV, Q/S 1.15 mV; T wave upright
[M11] Lead V4: ST(J+60) +0.036 mV (within thresholds); R 0.97 mV, Q/S 0.71 mV; T wave upright
[M12] Lead V5: ST(J+60) +0.026 mV (within thresholds); R 0.60 mV, Q/S 0.09 mV; T wave upright
[M13] Lead V6: ST(J+60) +0.006 mV (within thresholds); R 0.61 mV, Q/S 0.01 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.60; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T2] (similarity 0.59; topic MI / territory-localization)
     The distribution of Q waves and ST-T changes across the twelve leads maps closely onto the coronary territory responsible for the infarction, and this localization is a routine part of ECG interpretation in suspected MI. Changes confined to II, III, and aVF localize to the inferior wall and right coronary artery; changes in V1 through V4 localize to the anterior wall and left anterior descending artery; and changes in I, aVL, V5, and V6 localize to the lateral wall and left circumflex artery or diagonal branches. Combined territories, such as anterolateral or inferoposterior involvement, suggest more extensive disease or occlusion of a more proximal vessel segment supplying multiple territories.

[T3] (similarity 0.58; topic MI / pathological-Q-wave)
     Pathological Q waves are wide, deep deflections at the onset of the QRS complex that indicate loss of viable myocardial electrical activity, most commonly from a completed myocardial infarction. To be considered pathological, a Q wave should be at least 40 milliseconds wide or at least 25% of the amplitude of the R-wave in the same lead, and it should appear in a distribution consistent with a coronary territory rather than an isolated lead. Pathological Q waves typically develop hours to days after the onset of a transmural infarction and, once established, usually persist indefinitely as a permanent marker of prior myocardial injury, even after the acute ST changes have resolved.

[T4] (similarity 0.57; topic STTC / differential-diagnosis)
     Differentiating nonspecific ST-T changes from acute myocardial infarction relies on several features working together rather than any single criterion. Acute MI tends to show convex or tombstone ST elevation localized to a coronary territory, accompanied by reciprocal changes in electrically opposite leads and evolving morphology on serial ECGs; nonspecific ST-T change is more often flat or minimally deviated, diffusely distributed, lacking reciprocal depression, and stable over time. Clinical context — chest pain characteristics, cardiac biomarkers, and prior tracings for comparison — remains essential, since ECG morphology alone cannot always reliably distinguish benign nonspecific change from evolving ischemia, especially in patients with baseline conduction abnormalities.

[T5] (similarity 0.53; topic NORM / septal-Q-wave)
     Small septal Q waves are a normal finding in the lateral leads I, aVL, V5, and V6, produced by the earliest phase of ventricular depolarization as the impulse travels left to right across the interventricular septum before spreading through the rest of the ventricular myocardium. To be considered normal, these Q waves must be narrow, less than 40 milliseconds in duration, and shallow, less than 25% of the amplitude of the R-wave that follows in the same lead. Q waves that are wider, deeper, or present in leads where they are not expected are termed pathological and suggest prior myocardial infarction rather than a normal septal pattern.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.99) training record 5015; true labels: NORM; model predicted NORM (0.88) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V6, V5, aVR, II; undelineated samples in V3. Towards MI over NORM: QRS complex in V3, V4, V2, aVL, III. Total net evidence positive."

[C2] (similarity 0.99) training record 3700; true labels: NORM; model predicted NORM (0.95) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in aVR, II, V5, V6; undelineated samples in aVR. Towards MI over NORM: QRS complex in V1, V4, aVL, III, V3. Total net evidence positive."

[C3] (similarity 0.98) training record 8353; true labels: NORM; model predicted NORM (0.96) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in II, aVF, aVR; undelineated samples in II, aVR. Towards MI over NORM: QRS complex in V3, V4, aVL; undelineated samples in V1, V4. Total net evidence positive."

[C4] (similarity 0.98) training record 4450; true labels: STTC; model predicted CD (0.41) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: QRS complex in aVF, aVL, III, II; undelineated samples in V1. Towards HYP over CD: QRS complex in V1, I, aVR, V3; ST segment in aVR. Total net evidence positive."

[C5] (similarity 0.98) training record 511; true labels: STTC; model predicted MI (0.72) contrasted with STTC; attribution summary: "MI (myocardial infarction) versus STTC (ST/T change). Towards MI over STTC: QRS complex in V4, aVL, V3, V5, III. Towards STTC over MI: QRS complex in aVR, V6, II; undelineated samples in V2, I. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model scored Normal ECG (NORM) above Myocardial Infarction (MI). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "No class is called positive at its validation-tuned threshold; the highest probability is NORM (0.40)." "The attribution evidence (ΔIG) explains why NORM scored above MI."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin".
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards NORM over MI" (supporting cells) or "pushed the model towards MI over NORM" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for NORM to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards NORM over MI, and what pushed it towards MI
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
