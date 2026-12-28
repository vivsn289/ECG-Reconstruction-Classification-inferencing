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
  Normal ECG (NORM): 0.28 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.54 (threshold 0.33) -> called POSITIVE
  ST/T Change (STTC): 0.09 (threshold 0.34) -> not called
  Conduction Disturbance (CD): 0.11 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.06 (threshold 0.30) -> not called

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): MI (0.54).
Predicted class (highest calibrated probability): Myocardial Infarction (MI), 0.54.
Contrast class: Normal ECG (NORM), 0.28 (the runner-up).

All attribution evidence below is evidence for MI over NORM, or for NORM over MI: it explains why MI scored above NORM. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(MI) − IG(NORM), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards MI over NORM; negative = towards NORM over MI. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: -0.014 (NEGATIVE).
     Cells supporting MI over NORM (share >= 0.01): 5, summed share +0.122.
     Cells supporting NORM over MI (share <= -0.01): 5, summed share -0.089.
     Warnings: the record's total net ΔIG is negative: relative to a flat baseline, most attribution points towards the contrast class.

Supporting cells (top 5, towards MI over NORM):
  [E1] Lead V2, QRS complex: signed share +0.043 (pushed the model towards MI over NORM)
  [E2] Lead V1, QRS complex: signed share +0.034 (pushed the model towards MI over NORM)
  [E3] Lead V3, QRS complex: signed share +0.020 (pushed the model towards MI over NORM)
  [E4] Lead III, QRS complex: signed share +0.015 (pushed the model towards MI over NORM)
  [E5] Lead aVF, QRS complex: signed share +0.012 (pushed the model towards MI over NORM)

Opposing cells (top 5, towards NORM over MI):
  [E6] Lead V4, QRS complex: signed share -0.020 (pushed the model towards NORM over MI)
  [E7] Lead aVR, QRS complex: signed share -0.020 (pushed the model towards NORM over MI)
  [E8] Lead V2, undelineated samples (no wave label) [NOT a waveform segment: do not name a wave for it]: signed share -0.018 (pushed the model towards NORM over MI)
  [E9] Lead V5, QRS complex: signed share -0.017 (pushed the model towards NORM over MI)
  [E10] Lead V5, undelineated samples (no wave label) [NOT a waveform segment: do not name a wave for it]: signed share -0.014 (pushed the model towards NORM over MI)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 119 ms: borderline (110-119 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 2.88 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + Q/S(V3) = 1.46 mV (criterion > 2.0 mV for female: not met). Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.046 mV (within thresholds); R 0.32 mV, Q/S 0.10 mV; T wave upright
[M3] Lead II: ST(J+60) -0.052 mV (depressed); R 0.85 mV, Q/S 0.10 mV; T wave upright
[M4] Lead III: ST(J+60) -0.018 mV (within thresholds); R 0.61 mV, Q/S 0.06 mV; T wave flat UNCERTAIN
[M5] Lead aVR: ST(J+60) +0.046 mV (within thresholds); R 0.10 mV, Q/S 0.59 mV; T wave inverted
[M6] Lead aVL: ST(J+60) -0.015 mV (within thresholds); R 0.06 mV, Q/S 0.27 mV; T wave upright
[M7] Lead aVF: ST(J+60) -0.037 mV (within thresholds); R 0.69 mV, Q/S 0.06 mV; T wave upright
[M8] Lead V1: ST(J+60) +0.061 mV (within thresholds); R 0.02 mV, Q/S 1.55 mV; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) +0.112 mV (within thresholds; elevation threshold 0.15 mV); R 0.11 mV, Q/S 2.65 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.047 mV (within thresholds; elevation threshold 0.15 mV); R 0.35 mV, Q/S 1.40 mV; T wave upright
[M11] Lead V4: ST(J+60) -0.034 mV (within thresholds); R 0.80 mV, Q/S 0.74 mV; T wave upright
[M12] Lead V5: ST(J+60) -0.058 mV (depressed); R 1.33 mV, Q/S 0.40 mV; T wave upright
[M13] Lead V6: ST(J+60) -0.071 mV (depressed); R 1.25 mV, Q/S 0.10 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.61; topic MI / territory-localization)
     The distribution of Q waves and ST-T changes across the twelve leads maps closely onto the coronary territory responsible for the infarction, and this localization is a routine part of ECG interpretation in suspected MI. Changes confined to II, III, and aVF localize to the inferior wall and right coronary artery; changes in V1 through V4 localize to the anterior wall and left anterior descending artery; and changes in I, aVL, V5, and V6 localize to the lateral wall and left circumflex artery or diagonal branches. Combined territories, such as anterolateral or inferoposterior involvement, suggest more extensive disease or occlusion of a more proximal vessel segment supplying multiple territories.

[T2] (similarity 0.61; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T3] (similarity 0.60; topic STTC / differential-diagnosis)
     Differentiating nonspecific ST-T changes from acute myocardial infarction relies on several features working together rather than any single criterion. Acute MI tends to show convex or tombstone ST elevation localized to a coronary territory, accompanied by reciprocal changes in electrically opposite leads and evolving morphology on serial ECGs; nonspecific ST-T change is more often flat or minimally deviated, diffusely distributed, lacking reciprocal depression, and stable over time. Clinical context — chest pain characteristics, cardiac biomarkers, and prior tracings for comparison — remains essential, since ECG morphology alone cannot always reliably distinguish benign nonspecific change from evolving ischemia, especially in patients with baseline conduction abnormalities.

[T4] (similarity 0.58; topic MI / pathological-Q-wave)
     Pathological Q waves are wide, deep deflections at the onset of the QRS complex that indicate loss of viable myocardial electrical activity, most commonly from a completed myocardial infarction. To be considered pathological, a Q wave should be at least 40 milliseconds wide or at least 25% of the amplitude of the R-wave in the same lead, and it should appear in a distribution consistent with a coronary territory rather than an isolated lead. Pathological Q waves typically develop hours to days after the onset of a transmural infarction and, once established, usually persist indefinitely as a permanent marker of prior myocardial injury, even after the acute ST changes have resolved.

[T5] (similarity 0.54; topic MI / posterior-MI)
     Posterior myocardial infarction is electrocardiographically silent on the standard twelve-lead ECG because no leads directly face the posterior wall of the left ventricle, and it must instead be inferred from mirror-image changes in the anterior precordial leads. Horizontal ST depression, tall broad R-waves, and upright T-waves in leads V1 through V3 are the reciprocal equivalent of ST elevation, Q waves, and T-wave inversion that would be seen if posterior leads V7 through V9 were recorded directly. Posterior MI most often occurs in conjunction with inferior or lateral infarction due to shared blood supply from the right coronary or left circumflex artery, and isolated posterior involvement is easily missed without a high index of suspicion.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.98) training record 10418; true labels: NORM; model predicted MI (0.55) contrasted with NORM; attribution summary: "MI (myocardial infarction) versus NORM (normal ECG). Towards MI over NORM: QRS complex in V4, V3, V1, V2; PR segment in V1. Towards NORM over MI: undelineated samples in III, V5, V6; QRS complex in II, aVR. Total net evidence positive."

[C2] (similarity 0.98) training record 511; true labels: STTC; model predicted MI (0.72) contrasted with STTC; attribution summary: "MI (myocardial infarction) versus STTC (ST/T change). Towards MI over STTC: QRS complex in V4, aVL, V3, V5, III. Towards STTC over MI: QRS complex in aVR, V6, II; undelineated samples in V2, I. Total net evidence positive."

[C3] (similarity 0.98) training record 12854; true labels: CD; model predicted CD (0.97) contrasted with HYP; attribution summary: "CD (conduction disturbance) versus HYP (hypertrophy). Towards CD over HYP: QRS complex in aVR, V3, I, II; T wave in V3. Towards HYP over CD: undelineated samples in V3, V2; QRS complex in V5, V1, V4. Total net evidence positive."

[C4] (similarity 0.98) training record 5015; true labels: NORM; model predicted NORM (0.88) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V6, V5, aVR, II; undelineated samples in V3. Towards MI over NORM: QRS complex in V3, V4, V2, aVL, III. Total net evidence positive."

[C5] (similarity 0.98) training record 8340; true labels: CD, NORM; model predicted NORM (0.93) contrasted with CD; attribution summary: "NORM (normal ECG) versus CD (conduction disturbance). Towards NORM over CD: QRS complex in V6, V2, V1, V5; undelineated samples in V3. Towards CD over NORM: QRS complex in V3, aVR, V4, III; undelineated samples in V1. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model scored Myocardial Infarction (MI) above Normal ECG (NORM). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "Called positive at the validation-tuned thresholds: MI (0.54)." "The attribution evidence (ΔIG) explains why MI scored above NORM."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin".
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards MI over NORM" (supporting cells) or "pushed the model towards NORM over MI" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for MI to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.
11. THIS RECORD: the total net ΔIG is -0.014 and 5 cell(s) support MI [E0]. Say so explicitly, early: the evidence is described relative to a flat baseline, and the regions listed mainly argue for NORM, not for MI. Do not invent supporting evidence to fill the gap.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards MI over NORM, and what pushed it towards NORM
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
