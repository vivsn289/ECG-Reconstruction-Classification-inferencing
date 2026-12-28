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
  Normal ECG (NORM): 0.00 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.86 (threshold 0.33) -> called POSITIVE
  ST/T Change (STTC): 0.58 (threshold 0.34) -> called POSITIVE
  Conduction Disturbance (CD): 0.26 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.03 (threshold 0.30) -> not called

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): MI (0.86), STTC (0.58).
Predicted class (highest calibrated probability): Myocardial Infarction (MI), 0.86.
Contrast class: ST/T Change (STTC), 0.58 (the runner-up).
NOTE: both MI and STTC are called positive; the evidence describes what made MI score higher than STTC, not why STTC was rejected.

All attribution evidence below is evidence for MI over STTC, or for STTC over MI: it explains why MI scored above STTC. It says what moved the model, not what the ECG shows.

## BLOCK 2: ATTRIBUTION EVIDENCE (contrastive Integrated Gradients, ΔIG)

ΔIG = IG(MI) − IG(STTC), computed against a flat baseline (each lead's mean value). A cell is one lead x one waveform segment. Signed share = the cell's net ΔIG / the record's total |ΔIG|: positive = pushed the model towards MI over STTC; negative = towards STTC over MI. This is model attribution, not a measurement of the ECG.

[E0] Evidence status
     Delineation quality: partial. Granularity: lead x segment cells.
     Total net ΔIG share: +0.083 (positive).
     Cells supporting MI over STTC (share >= 0.01): 5, summed share +0.099.
     Cells supporting STTC over MI (share <= -0.01): 2, summed share -0.032.
     Warnings: delineation quality is partial: segment boundaries are less reliable.

Supporting cells (top 5, towards MI over STTC):
  [E1] Lead V3, QRS complex: signed share +0.029 (pushed the model towards MI over STTC)
  [E2] Lead V1, QRS complex: signed share +0.024 (pushed the model towards MI over STTC)
  [E3] Lead V2, QRS complex: signed share +0.017 (pushed the model towards MI over STTC)
  [E4] Lead aVL, QRS complex: signed share +0.015 (pushed the model towards MI over STTC)
  [E5] Lead III, QRS complex: signed share +0.013 (pushed the model towards MI over STTC)

Opposing cells (top 5, towards STTC over MI):
  [E6] Lead V2, undelineated samples (no wave label) [NOT a waveform segment: do not name a wave for it]: signed share -0.020 (pushed the model towards STTC over MI)
  [E7] Lead aVR, QRS complex: signed share -0.012 (pushed the model towards STTC over MI)

## BLOCK 3: MEASURED WAVEFORM FEATURES (from the signal, independent of the model)

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 86 ms: normal (< 110 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 1.24 mV (criterion >= 3.5 mV: not met) UNCERTAIN; Cornell voltage R(aVL) + Q/S(V3) = 2.42 mV (criterion > 2.0 mV for female: MET) UNCERTAIN. Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.050 mV (depressed) UNCERTAIN; R 1.16 mV, Q/S 0.08 mV UNCERTAIN; T wave upright UNCERTAIN
[M3] Lead II: ST(J+60) +0.007 mV (within thresholds) UNCERTAIN; R 0.33 mV, Q/S 0.03 mV UNCERTAIN; T wave flat UNCERTAIN
[M4] Lead III: ST(J+60) +0.060 mV (within thresholds) UNCERTAIN; R 0.19 mV, Q/S 0.84 mV UNCERTAIN; T wave flat UNCERTAIN
[M5] Lead aVR: ST(J+60) +0.027 mV (within thresholds) UNCERTAIN; R 0.03 mV, Q/S 0.75 mV UNCERTAIN; T wave flat UNCERTAIN
[M6] Lead aVL: ST(J+60) -0.056 mV (depressed) UNCERTAIN; R 1.00 mV, Q/S 0.13 mV UNCERTAIN; T wave flat UNCERTAIN
[M7] Lead aVF: ST(J+60) +0.040 mV (within thresholds) UNCERTAIN; R 0.18 mV, Q/S 0.26 mV UNCERTAIN; T wave flat UNCERTAIN
[M8] Lead V1: ST(J+60) +0.061 mV (within thresholds) UNCERTAIN; R 0.07 mV, Q/S 0.97 mV UNCERTAIN; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) +0.075 mV (within thresholds; elevation threshold 0.15 mV) UNCERTAIN; R 0.29 mV, Q/S 1.70 mV UNCERTAIN; T wave upright UNCERTAIN
[M10] Lead V3: ST(J+60) +0.091 mV (within thresholds; elevation threshold 0.15 mV) UNCERTAIN; R 0.40 mV, Q/S 1.42 mV UNCERTAIN; T wave flat UNCERTAIN
[M11] Lead V4: ST(J+60) +0.040 mV (within thresholds) UNCERTAIN; R 0.19 mV, Q/S 0.58 mV UNCERTAIN; T wave flat UNCERTAIN
[M12] Lead V5: ST(J+60) +0.024 mV (within thresholds) UNCERTAIN; R 0.27 mV, Q/S 0.24 mV UNCERTAIN; T wave flat UNCERTAIN
[M13] Lead V6: ST(J+60) +0.002 mV (within thresholds) UNCERTAIN; R 0.23 mV, Q/S 0.02 mV UNCERTAIN; T wave flat UNCERTAIN

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

[T1] (similarity 0.67; topic STTC / differential-diagnosis)
     Differentiating nonspecific ST-T changes from acute myocardial infarction relies on several features working together rather than any single criterion. Acute MI tends to show convex or tombstone ST elevation localized to a coronary territory, accompanied by reciprocal changes in electrically opposite leads and evolving morphology on serial ECGs; nonspecific ST-T change is more often flat or minimally deviated, diffusely distributed, lacking reciprocal depression, and stable over time. Clinical context — chest pain characteristics, cardiac biomarkers, and prior tracings for comparison — remains essential, since ECG morphology alone cannot always reliably distinguish benign nonspecific change from evolving ischemia, especially in patients with baseline conduction abnormalities.

[T2] (similarity 0.66; topic CD / LBBB)
     Left bundle branch block produces a widened QRS complex, generally 120 milliseconds or greater, with a broad, notched or slurred monophasic R-wave in the lateral leads I, aVL, V5, and V6, and a corresponding deep, broad S-wave in V1, often with a QS or rS morphology. The normal septal Q waves in the lateral leads are absent because septal depolarization is reversed, proceeding right to left rather than left to right. LBBB also produces secondary, discordant ST-T wave changes that are opposite in direction to the major QRS deflection, which substantially complicates the diagnosis of concurrent myocardial ischemia or infarction using standard ST elevation criteria.

[T3] (similarity 0.61; topic MI / territory-localization)
     The distribution of Q waves and ST-T changes across the twelve leads maps closely onto the coronary territory responsible for the infarction, and this localization is a routine part of ECG interpretation in suspected MI. Changes confined to II, III, and aVF localize to the inferior wall and right coronary artery; changes in V1 through V4 localize to the anterior wall and left anterior descending artery; and changes in I, aVL, V5, and V6 localize to the lateral wall and left circumflex artery or diagonal branches. Combined territories, such as anterolateral or inferoposterior involvement, suggest more extensive disease or occlusion of a more proximal vessel segment supplying multiple territories.

[T4] (similarity 0.61; topic MI / temporal-evolution)
     The electrocardiographic appearance of myocardial infarction evolves in a predictable sequence over hours to weeks. In the hyperacute phase, minutes after occlusion, T-waves become tall and peaked. Within the first hours, ST segment elevation develops and progressively increases. Over the following hours to a day or two, R-wave amplitude diminishes and pathological Q waves begin to form as the ST elevation gradually resolves. In the subsequent days to weeks, T-waves invert and the ST segment returns toward baseline. By the chronic phase, weeks to months later, Q waves typically persist as a permanent marker while the ST segment and T-wave often normalize. Recognizing which stage a tracing represents helps estimate how long ago the infarction occurred.

[T5] (similarity 0.60; topic MI / right-ventricular-MI)
     Right ventricular myocardial infarction occurs in a substantial minority of inferior MI cases due to shared blood supply from the right coronary artery and is detected using the right-sided precordial lead V4R, where ST elevation of 1 millimeter or more indicates right ventricular involvement. Because right-sided leads are not part of the standard twelve-lead ECG, right ventricular infarction is easily missed unless specifically sought in a patient presenting with inferior ST elevation. Recognizing right ventricular involvement is clinically important because these patients are preload-dependent and can develop severe hypotension with nitrates or other preload-reducing agents that are otherwise routine in MI management.

Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.99) training record 12979; true labels: CD, STTC; model predicted STTC (0.63) contrasted with CD; attribution summary: "STTC (ST/T change) versus CD (conduction disturbance). Towards STTC over CD: QRS complex in II; P wave in V3. Towards CD over STTC: QRS complex in I, V3, aVR; undelineated samples in V2, V1. Total net evidence negative."

[C2] (similarity 0.99) training record 19215; true labels: CD; model predicted CD (0.98) contrasted with NORM; attribution summary: "CD (conduction disturbance) versus NORM (normal ECG). Towards CD over NORM: QRS complex in aVF, III, II, V2, aVL. Towards NORM over CD: undelineated samples in V1. Total net evidence positive."

[C3] (similarity 0.99) training record 990; true labels: MI, STTC; model predicted STTC (0.86) contrasted with MI; attribution summary: "STTC (ST/T change) versus MI (myocardial infarction). Towards STTC over MI: QRS complex in V2, V3, V6, V1. Towards MI over STTC: QRS complex in I, aVL; undelineated samples in V5. Total net evidence negative."

[C4] (similarity 0.99) training record 13694; true labels: HYP, STTC; model predicted STTC (0.96) contrasted with HYP; attribution summary: "STTC (ST/T change) versus HYP (hypertrophy). Towards STTC over HYP: QRS complex in aVR, II; undelineated samples in V2. Towards HYP over STTC: QRS complex in V4, V5, aVL; undelineated samples in V5. Total net evidence negative."

[C5] (similarity 0.99) training record 2219; true labels: HYP, STTC; model predicted HYP (0.94) contrasted with STTC; attribution summary: "HYP (hypertrophy) versus STTC (ST/T change). Towards HYP over STTC: QRS complex in V5, V6, V4, aVL; undelineated samples in V1. Towards STTC over HYP: QRS complex in V2, V3. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model scored Myocardial Infarction (MI) above ST/T Change (STTC) (both are called positive). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "Called positive at the validation-tuned thresholds: MI (0.86), STTC (0.58)." "The attribution evidence (ΔIG) explains why MI scored above STTC." "Both MI and STTC are called positive; the evidence describes what made MI score higher than STTC, not why STTC was rejected."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin". Here MI, STTC are all called positive.
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards MI over STTC" (supporting cells) or "pushed the model towards STTC over MI" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for MI to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards MI over STTC, and what pushed it towards STTC
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
