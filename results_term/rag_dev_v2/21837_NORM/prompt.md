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
  Normal ECG (NORM): 0.98 (threshold 0.44) -> called POSITIVE
  Myocardial Infarction (MI): 0.00 (threshold 0.33) -> not called
  ST/T Change (STTC): 0.02 (threshold 0.34) -> not called
  Conduction Disturbance (CD): 0.00 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.00 (threshold 0.30) -> not called

Predicted class (highest calibrated probability): Normal ECG (NORM), 0.98.
Contrast class: Myocardial Infarction (MI), 0.00. The runner-up (STTC, 0.02) is below 0.1, so the contrast is the class most often confused with NORM on validation data, chosen in advance.
NOTE: the contrast class has a low probability (0.00); the model does not seriously consider it.

All attribution evidence below is evidence for NORM over MI, or for MI over NORM. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(NORM) − IG(MI), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards NORM over MI; negative = towards MI over NORM. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: +0.111 (positive).
     Cells supporting NORM over MI (share >= 0.01): 7, summed share +0.207.
     Cells supporting MI over NORM (share <= -0.01): 5, summed share -0.118.
     Warnings: the contrast class has a calibrated probability below 0.1; the runner-up was below 0.1, so the pre-registered confusable class is used as the contrast.

Supporting cells (top 5, towards NORM over MI):
  [E1] Lead aVR, QRS complex: signed share +0.057 (pushed the model towards NORM over MI)
  [E2] Lead II, QRS complex: signed share +0.043 (pushed the model towards NORM over MI)
  [E3] Lead V6, QRS complex: signed share +0.038 (pushed the model towards NORM over MI)
  [E4] Lead aVR, T wave: signed share +0.020 (pushed the model towards NORM over MI)
  [E5] Lead aVF, QRS complex: signed share +0.019 (pushed the model towards NORM over MI)

Opposing cells (top 5, towards MI over NORM):
  [E6] Lead V4, QRS complex: signed share -0.046 (pushed the model towards MI over NORM)
  [E7] Lead V3, QRS complex: signed share -0.021 (pushed the model towards MI over NORM)
  [E8] Lead V2, QRS complex: signed share -0.019 (pushed the model towards MI over NORM)
  [E9] Lead aVL, QRS complex: signed share -0.017 (pushed the model towards MI over NORM)
  [E10] Lead V1, QRS complex: signed share -0.015 (pushed the model towards MI over NORM)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. Values marked UNCERTAIN come from less reliable delineation.

[M1] Record level: QRS duration 135 ms: prolonged (>= 120 ms); Sokolow-Lyon voltage S(V1) + max R(V5, V6) = 2.29 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + S(V3) = 1.19 mV (criterion > 2.8 mV for male: not met). Notes: QRS duration and boundaries come from lead II and are the same for all leads; at 100 Hz they are resolved to 10 ms. In genuinely wide QRS the delineated QRS is often shorter than the true QRS (boundaries capped at R +/- 120 ms), so a wide QRS can be underestimated and terminal S waves cut. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) +0.02 mV (within thresholds); R 0.89 mV, S 0.03 mV; T wave upright
[M3] Lead II: ST(J+60) +0.03 mV (within thresholds); R 0.81 mV, S 0.02 mV; T wave upright
[M4] Lead III: ST(J+60) -0.00 mV (within thresholds); R 0.05 mV, S 0.10 mV; T wave flat
[M5] Lead aVR: ST(J+60) -0.03 mV (within thresholds); R 0.03 mV, S 0.41 mV; T wave inverted
[M6] Lead aVL: ST(J+60) +0.01 mV (within thresholds); R 0.49 mV, S 0.02 mV; T wave upright
[M7] Lead aVF: ST(J+60) +0.01 mV (within thresholds); R 0.36 mV, S 0.01 mV; T wave flat
[M8] Lead V1: ST(J+60) +0.11 mV (elevated); R 0.30 mV, S 0.65 mV; T wave flat
[M9] Lead V2: ST(J+60) +0.23 mV (elevated; elevation threshold 0.20 mV); R 1.11 mV, S 0.82 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.16 mV (within thresholds; elevation threshold 0.20 mV); R 1.34 mV, S 0.71 mV; T wave upright
[M11] Lead V4: ST(J+60) +0.10 mV (within thresholds); R 1.69 mV, S 0.46 mV; T wave upright
[M12] Lead V5: ST(J+60) +0.04 mV (within thresholds); R 1.65 mV, S 0.12 mV; T wave upright
[M13] Lead V6: ST(J+60) -0.00 mV (within thresholds); R 1.11 mV, S 0.03 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.63; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T2] (similarity 0.62; topic MI / pathological-Q-wave)
     Pathological Q waves are wide, deep deflections at the onset of the QRS complex that indicate loss of viable myocardial electrical activity, most commonly from a completed myocardial infarction. To be considered pathological, a Q wave should be at least 40 milliseconds wide or at least 25% of the amplitude of the R-wave in the same lead, and it should appear in a distribution consistent with a coronary territory rather than an isolated lead. Pathological Q waves typically develop hours to days after the onset of a transmural infarction and, once established, usually persist indefinitely as a permanent marker of prior myocardial injury, even after the acute ST changes have resolved.

[T3] (similarity 0.60; topic MI / territory-localization)
     The distribution of Q waves and ST-T changes across the twelve leads maps closely onto the coronary territory responsible for the infarction, and this localization is a routine part of ECG interpretation in suspected MI. Changes confined to II, III, and aVF localize to the inferior wall and right coronary artery; changes in V1 through V4 localize to the anterior wall and left anterior descending artery; and changes in I, aVL, V5, and V6 localize to the lateral wall and left circumflex artery or diagonal branches. Combined territories, such as anterolateral or inferoposterior involvement, suggest more extensive disease or occlusion of a more proximal vessel segment supplying multiple territories.

[T4] (similarity 0.58; topic MI / temporal-evolution)
     The electrocardiographic appearance of myocardial infarction evolves in a predictable sequence over hours to weeks. In the hyperacute phase, minutes after occlusion, T-waves become tall and peaked. Within the first hours, ST segment elevation develops and progressively increases. Over the following hours to a day or two, R-wave amplitude diminishes and pathological Q waves begin to form as the ST elevation gradually resolves. In the subsequent days to weeks, T-waves invert and the ST segment returns toward baseline. By the chronic phase, weeks to months later, Q waves typically persist as a permanent marker while the ST segment and T-wave often normalize. Recognizing which stage a tracing represents helps estimate how long ago the infarction occurred.

[T5] (similarity 0.56; topic NORM / septal-Q-wave)
     Small septal Q waves are a normal finding in the lateral leads I, aVL, V5, and V6, produced by the earliest phase of ventricular depolarization as the impulse travels left to right across the interventricular septum before spreading through the rest of the ventricular myocardium. To be considered normal, these Q waves must be narrow, less than 40 milliseconds in duration, and shallow, less than 25% of the amplitude of the R-wave that follows in the same lead. Q waves that are wider, deeper, or present in leads where they are not expected are termed pathological and suggest prior myocardial infarction rather than a normal septal pattern.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 1.00) training record 12099; true labels: NORM; model predicted NORM (0.94) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in aVR, II, V6, aVF; T wave in aVR. Towards MI over NORM: QRS complex in V3, V4, aVL, V2, V1. Total net evidence positive."

[C2] (similarity 1.00) training record 12104; true labels: NORM; model predicted NORM (0.97) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in aVR, II, V6, aVF; T wave in aVR. Towards MI over NORM: QRS complex in V1, V4, V3, V2, aVL. Total net evidence positive."

[C3] (similarity 1.00) training record 20044; true labels: NORM; model predicted NORM (0.94) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in aVR, II, V6, aVF; T wave in aVR. Towards MI over NORM: QRS complex in V2, V3, V1, V4, aVL. Total net evidence positive."

[C4] (similarity 1.00) training record 19919; true labels: NORM; model predicted NORM (0.97) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in aVR, II, aVF, V6; T wave in aVR. Towards MI over NORM: QRS complex in V2, V1, aVL, V4, V3. Total net evidence positive."

[C5] (similarity 1.00) training record 1191; true labels: NORM; model predicted NORM (0.94) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in aVR, II, V6, aVF; T wave in aVR. Towards MI over NORM: QRS complex in V4, V3, V1, aVL. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model predicted Normal ECG (NORM) rather than Myocardial Infarction (MI). Rules:

1. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
2. Describe attribution evidence (E tags) only as "pushed the model towards NORM over MI" (supporting cells) or "pushed the model towards MI over NORM" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
3. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
4. Never attribute the decision for NORM to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
5. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
6. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
7. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.

Structure (plain text, short headings, one claim per sentence):
  Summary (1-2 sentences)
  Attribution evidence: what pushed the model towards NORM over MI, and what pushed it towards MI
  Measured findings
  Reference context (textbook / similar cases)
  Limitations and confidence

Begin.
