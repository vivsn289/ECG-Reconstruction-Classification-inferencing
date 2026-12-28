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
  Normal ECG (NORM): 0.11 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.16 (threshold 0.33) -> not called
  ST/T Change (STTC): 0.81 (threshold 0.34) -> called POSITIVE
  Conduction Disturbance (CD): 0.07 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.06 (threshold 0.30) -> not called

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): STTC (0.81).
Predicted class (highest calibrated probability): ST/T Change (STTC), 0.81.
Contrast class: Myocardial Infarction (MI), 0.16 (the runner-up).

All attribution evidence below is evidence for STTC over MI, or for MI over STTC: it explains why STTC scored above MI. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(STTC) − IG(MI), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards STTC over MI; negative = towards MI over STTC. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: ok. Granularity: lead x segment cells.
     Total net ΔIG share: -0.017 (NEGATIVE).
     Cells supporting STTC over MI (share >= 0.01): 5, summed share +0.098.
     Cells supporting MI over STTC (share <= -0.01): 5, summed share -0.150.
     Warnings: the record's total net ΔIG is negative: relative to a flat baseline, most attribution points towards the contrast class.

Supporting cells (top 5, towards STTC over MI):
  [E1] Lead V4, QRS complex: signed share +0.026 (pushed the model towards STTC over MI)
  [E2] Lead II, ST segment: signed share +0.023 (pushed the model towards STTC over MI)
  [E3] Lead aVR, QRS complex: signed share +0.018 (pushed the model towards STTC over MI)
  [E4] Lead aVR, ST segment: signed share +0.016 (pushed the model towards STTC over MI)
  [E5] Lead V6, QRS complex: signed share +0.014 (pushed the model towards STTC over MI)

Opposing cells (top 5, towards MI over STTC):
  [E6] Lead V1, QRS complex: signed share -0.078 (pushed the model towards MI over STTC)
  [E7] Lead V3, QRS complex: signed share -0.024 (pushed the model towards MI over STTC)
  [E8] Lead V2, QRS complex: signed share -0.022 (pushed the model towards MI over STTC)
  [E9] Lead III, QRS complex: signed share -0.015 (pushed the model towards MI over STTC)
  [E10] Lead V1, ST segment: signed share -0.011 (pushed the model towards MI over STTC)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 106 ms: normal (< 110 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 1.76 mV (criterion >= 3.5 mV: not met); Cornell voltage R(aVL) + Q/S(V3) = 0.99 mV (criterion > 2.0 mV for female: not met). Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.008 mV (within thresholds); R 0.29 mV, Q/S 0.08 mV; T wave flat UNCERTAIN
[M3] Lead II: ST(J+60) -0.049 mV (within thresholds); R 0.76 mV, Q/S 0.08 mV; T wave flat UNCERTAIN
[M4] Lead III: ST(J+60) -0.048 mV (within thresholds); R 0.54 mV, Q/S 0.06 mV; T wave flat UNCERTAIN
[M5] Lead aVR: ST(J+60) +0.031 mV (within thresholds); R 0.06 mV, Q/S 0.50 mV; T wave flat UNCERTAIN
[M6] Lead aVL: ST(J+60) +0.020 mV (within thresholds); R 0.06 mV, Q/S 0.24 mV; T wave flat UNCERTAIN
[M7] Lead aVF: ST(J+60) -0.052 mV (depressed); R 0.65 mV, Q/S 0.07 mV; T wave flat UNCERTAIN
[M8] Lead V1: ST(J+60) +0.041 mV (within thresholds); R 0.11 mV, Q/S 0.94 mV; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) +0.091 mV (within thresholds; elevation threshold 0.15 mV); R 0.17 mV, Q/S 1.38 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.015 mV (within thresholds; elevation threshold 0.15 mV); R 0.17 mV, Q/S 0.92 mV; T wave flat UNCERTAIN
[M11] Lead V4: ST(J+60) -0.052 mV (depressed); R 0.76 mV, Q/S 0.48 mV; T wave flat UNCERTAIN
[M12] Lead V5: ST(J+60) -0.064 mV (depressed); R 0.82 mV, Q/S 0.11 mV; T wave flat UNCERTAIN
[M13] Lead V6: ST(J+60) -0.042 mV (within thresholds); R 0.71 mV, Q/S 0.07 mV; T wave flat UNCERTAIN

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.63; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T2] (similarity 0.62; topic STTC / differential-diagnosis)
     Differentiating nonspecific ST-T changes from acute myocardial infarction relies on several features working together rather than any single criterion. Acute MI tends to show convex or tombstone ST elevation localized to a coronary territory, accompanied by reciprocal changes in electrically opposite leads and evolving morphology on serial ECGs; nonspecific ST-T change is more often flat or minimally deviated, diffusely distributed, lacking reciprocal depression, and stable over time. Clinical context — chest pain characteristics, cardiac biomarkers, and prior tracings for comparison — remains essential, since ECG morphology alone cannot always reliably distinguish benign nonspecific change from evolving ischemia, especially in patients with baseline conduction abnormalities.

[T3] (similarity 0.58; topic MI / STEMI-vs-NSTEMI)
     The distinction between ST-elevation myocardial infarction and non-ST-elevation myocardial infarction is primarily electrocardiographic, with STEMI defined by new ST elevation meeting specific amplitude thresholds in two contiguous leads, or new left bundle branch block in the appropriate clinical context, while NSTEMI presents with ST depression, T-wave inversion, or nonspecific changes despite biomarker evidence of myocardial necrosis. This distinction drives acute management, since STEMI mandates emergent reperfusion therapy while NSTEMI is typically managed with an initial period of medical stabilization and risk stratification before invasive evaluation. Both represent myocardial infarction pathologically, differing mainly in whether the occlusion is complete and transmural or partial and subendocardial.

[T4] (similarity 0.58; topic MI / ST-elevation)
     ST segment elevation across the anterior precordial leads V1 through V4 indicates acute anterior myocardial infarction, most often due to occlusion of the left anterior descending coronary artery, which supplies the anterior wall and interventricular septum. Because the LAD supplies a large portion of the left ventricular myocardium, anterior MI tends to carry a worse prognosis than infarctions in other territories and is more frequently complicated by heart failure, ventricular arrhythmia, and conduction block, particularly when the occlusion is proximal to the first septal perforator. New poor R-wave progression or pathological Q waves in these same leads often develop as the infarction evolves over hours.

[T5] (similarity 0.57; topic MI / right-ventricular-MI)
     Right ventricular myocardial infarction occurs in a substantial minority of inferior MI cases due to shared blood supply from the right coronary artery and is detected using the right-sided precordial lead V4R, where ST elevation of 1 millimeter or more indicates right ventricular involvement. Because right-sided leads are not part of the standard twelve-lead ECG, right ventricular infarction is easily missed unless specifically sought in a patient presenting with inferior ST elevation. Recognizing right ventricular involvement is clinically important because these patients are preload-dependent and can develop severe hypotension with nitrates or other preload-reducing agents that are otherwise routine in MI management.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.99) training record 15405; true labels: STTC; model predicted STTC (0.83) contrasted with MI; attribution summary: "STTC (ST/T change) versus MI (myocardial infarction). Towards STTC over MI: QRS complex in V3, V4; ST segment in aVR, I, II. Towards MI over STTC: QRS complex in V5, V1, V6, aVL, aVR. Total net evidence negative."

[C2] (similarity 0.98) training record 21725; true labels: STTC; model predicted STTC (0.93) contrasted with CD; attribution summary: "STTC (ST/T change) versus CD (conduction disturbance). Towards STTC over CD: QRS complex in V6, V1, V2, V3; ST segment in aVR. Towards CD over STTC: QRS complex in V4, aVL, aVF, V5; ST segment in V5. Total net evidence negative."

[C3] (similarity 0.98) training record 9640; true labels: CD, MI, STTC; model predicted MI (0.91) contrasted with CD; attribution summary: "MI (myocardial infarction) versus CD (conduction disturbance). Towards MI over CD: QRS complex in V5, V6, V3, III. Towards CD over MI: QRS complex in V2, I, V1; ST segment in V5, V1. Total net evidence negative."

[C4] (similarity 0.98) training record 8859; true labels: MI; model predicted STTC (0.79) contrasted with MI; attribution summary: "STTC (ST/T change) versus MI (myocardial infarction). Towards STTC over MI: QRS complex in aVR, V5, II, V6; ST segment in V5. Towards MI over STTC: QRS complex in V4, V3, V2, aVL; ST segment in V1. Total net evidence negative."

[C5] (similarity 0.98) training record 2371; true labels: CD; model predicted MI (0.40) contrasted with NORM; attribution summary: "MI (myocardial infarction) versus NORM (normal ECG). Towards MI over NORM: ST segment in V1, V3; QRS complex in V3, V1, V4. Towards NORM over MI: QRS complex in aVR, V5, V6, II. Total net evidence negative."

## YOUR TASK

Write a short explanation of why the model scored ST/T Change (STTC) above Myocardial Infarction (MI). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "Called positive at the validation-tuned thresholds: STTC (0.81)." "The attribution evidence (ΔIG) explains why STTC scored above MI."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin".
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards STTC over MI" (supporting cells) or "pushed the model towards MI over STTC" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for STTC to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.
11. THIS RECORD: the total net ΔIG is -0.017 and 5 cell(s) support STTC [E0]. Say so explicitly, early: the evidence is described relative to a flat baseline, and the regions listed mainly argue for MI, not for STTC. Do not invent supporting evidence to fill the gap.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards STTC over MI, and what pushed it towards MI
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
