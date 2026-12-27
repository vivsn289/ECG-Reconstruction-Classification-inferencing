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
  Myocardial Infarction (MI): 0.67 (threshold 0.33) -> called POSITIVE
  ST/T Change (STTC): 0.58 (threshold 0.34) -> called POSITIVE
  Conduction Disturbance (CD): 0.06 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.64 (threshold 0.30) -> called POSITIVE

Predicted class (highest calibrated probability): Myocardial Infarction (MI), 0.67.
Contrast class: Hypertrophy (HYP), 0.64 (the runner-up).

All attribution evidence below is evidence for MI over HYP, or for HYP over MI. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(MI) − IG(HYP), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards MI over HYP; negative = towards HYP over MI. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: -0.012 (NEGATIVE).
     Cells supporting MI over HYP (share >= 0.01): 2, summed share +0.039.
     Cells supporting HYP over MI (share <= -0.01): 1, summed share -0.028.
     Warnings: the record's total net ΔIG is negative: relative to a flat baseline, most attribution points towards the contrast class.

Supporting cells (top 5, towards MI over HYP):
  [E1] Lead III, QRS complex: signed share +0.020 (pushed the model towards MI over HYP)
  [E2] Lead aVF, QRS complex: signed share +0.019 (pushed the model towards MI over HYP)

Opposing cells (top 5, towards HYP over MI):
  [E3] Lead V5, QRS complex: signed share -0.028 (pushed the model towards HYP over MI)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. Values marked UNCERTAIN come from less reliable delineation.

[M1] Record level: QRS duration 90 ms: normal (< 110 ms); Sokolow-Lyon voltage S(V1) + max R(V5, V6) = 3.31 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + S(V3) = 2.03 mV (criterion > 2.8 mV for male: not met). Notes: QRS duration and boundaries come from lead II and are the same for all leads; at 100 Hz they are resolved to 10 ms. In genuinely wide QRS the delineated QRS is often shorter than the true QRS (boundaries capped at R +/- 120 ms), so a wide QRS can be underestimated and terminal S waves cut. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.01 mV (within thresholds); R 0.05 mV, S 0.09 mV; T wave flat
[M3] Lead II: ST(J+60) +0.08 mV (within thresholds); R 1.00 mV, S 0.10 mV; T wave upright
[M4] Lead III: ST(J+60) +0.09 mV (within thresholds); R 1.04 mV, S 0.05 mV; T wave upright
[M5] Lead aVR: ST(J+60) -0.03 mV (within thresholds); R 0.08 mV, S 0.00 mV; T wave inverted
[M6] Lead aVL: ST(J+60) -0.04 mV (within thresholds); R 0.02 mV, S 0.52 mV; T wave inverted
[M7] Lead aVF: ST(J+60) +0.07 mV (within thresholds); R 1.03 mV, S 0.07 mV; T wave upright
[M8] Lead V1: ST(J+60) +0.02 mV (within thresholds); R 0.04 mV, S 0.00 mV; T wave flat
[M9] Lead V2: ST(J+60) +0.09 mV (within thresholds; elevation threshold 0.20 mV); R 0.09 mV, S 1.66 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.19 mV (within thresholds; elevation threshold 0.20 mV); R 0.32 mV, S 2.01 mV; T wave upright
[M11] Lead V4: ST(J+60) +0.07 mV (within thresholds); R 3.41 mV, S 0.94 mV; T wave upright
[M12] Lead V5: ST(J+60) +0.04 mV (within thresholds); R 3.31 mV, S 0.82 mV; T wave upright
[M13] Lead V6: ST(J+60) +0.01 mV (within thresholds); R 2.12 mV, S 0.33 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.58; topic MI / territory-localization)
     The distribution of Q waves and ST-T changes across the twelve leads maps closely onto the coronary territory responsible for the infarction, and this localization is a routine part of ECG interpretation in suspected MI. Changes confined to II, III, and aVF localize to the inferior wall and right coronary artery; changes in V1 through V4 localize to the anterior wall and left anterior descending artery; and changes in I, aVL, V5, and V6 localize to the lateral wall and left circumflex artery or diagonal branches. Combined territories, such as anterolateral or inferoposterior involvement, suggest more extensive disease or occlusion of a more proximal vessel segment supplying multiple territories.

[T2] (similarity 0.57; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T3] (similarity 0.56; topic MI / right-ventricular-MI)
     Right ventricular myocardial infarction occurs in a substantial minority of inferior MI cases due to shared blood supply from the right coronary artery and is detected using the right-sided precordial lead V4R, where ST elevation of 1 millimeter or more indicates right ventricular involvement. Because right-sided leads are not part of the standard twelve-lead ECG, right ventricular infarction is easily missed unless specifically sought in a patient presenting with inferior ST elevation. Recognizing right ventricular involvement is clinically important because these patients are preload-dependent and can develop severe hypotension with nitrates or other preload-reducing agents that are otherwise routine in MI management.

[T4] (similarity 0.55; topic MI / pathological-Q-wave)
     Pathological Q waves are wide, deep deflections at the onset of the QRS complex that indicate loss of viable myocardial electrical activity, most commonly from a completed myocardial infarction. To be considered pathological, a Q wave should be at least 40 milliseconds wide or at least 25% of the amplitude of the R-wave in the same lead, and it should appear in a distribution consistent with a coronary territory rather than an isolated lead. Pathological Q waves typically develop hours to days after the onset of a transmural infarction and, once established, usually persist indefinitely as a permanent marker of prior myocardial injury, even after the acute ST changes have resolved.

[T5] (similarity 0.53; topic MI / temporal-evolution)
     The electrocardiographic appearance of myocardial infarction evolves in a predictable sequence over hours to weeks. In the hyperacute phase, minutes after occlusion, T-waves become tall and peaked. Within the first hours, ST segment elevation develops and progressively increases. Over the following hours to a day or two, R-wave amplitude diminishes and pathological Q waves begin to form as the ST elevation gradually resolves. In the subsequent days to weeks, T-waves invert and the ST segment returns toward baseline. By the chronic phase, weeks to months later, Q waves typically persist as a permanent marker while the ST segment and T-wave often normalize. Recognizing which stage a tracing represents helps estimate how long ago the infarction occurred.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.78) training record 54; true labels: STTC; model predicted MI (0.34) contrasted with NORM; attribution summary: "MI (myocardial infarction) versus NORM (normal ECG). Towards MI over NORM: QRS complex in V1, aVL, V4, I, III. Towards NORM over MI: QRS complex in II, aVR, V2; PR segment in aVR, II. Total net evidence negative."

[C2] (similarity 0.75) training record 36; true labels: NORM; model predicted NORM (0.87) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in aVR, II. Towards MI over NORM: QRS complex in V1, aVL, V4, III, I. Total net evidence positive."

[C3] (similarity 0.75) training record 74; true labels: NORM; model predicted NORM (0.99) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V2, V5, II, I. Towards MI over NORM: QRS complex in aVF, V1, III, V3. Total net evidence positive."

[C4] (similarity 0.75) training record 21; true labels: NORM; model predicted NORM (0.98) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in II, aVR, V2, V5, V6. Towards MI over NORM: QRS complex in V1, aVF. Total net evidence positive."

[C5] (similarity 0.75) training record 13; true labels: NORM; model predicted NORM (0.88) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V2, aVR, V5, V3, V4. Towards MI over NORM: QRS complex in aVF, V1. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model predicted Myocardial Infarction (MI) rather than Hypertrophy (HYP). Rules:

1. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
2. Describe attribution evidence (E tags) only as "pushed the model towards MI over HYP" (supporting cells) or "pushed the model towards HYP over MI" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
3. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
4. Never attribute the decision for MI to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
5. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
6. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
7. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.
8. THIS RECORD: the total net ΔIG is -0.012 and 2 cell(s) support MI [E0]. Say so explicitly, early: the evidence is described relative to a flat baseline, and the regions listed mainly argue for HYP, not for MI. Do not invent supporting evidence to fill the gap.

Structure (plain text, short headings, one claim per sentence):
  Summary (1-2 sentences)
  Attribution evidence: what pushed the model towards MI over HYP, and what pushed it towards HYP
  Measured findings
  Reference context (textbook / similar cases)
  Limitations and confidence

Begin.
