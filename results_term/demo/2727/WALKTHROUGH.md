# Walkthrough: PTB-XL record 2727

One fold-9 record followed through every stage. It is an illustration, not a result: nothing here estimates how well
the system works in general. All numbers come from the pipeline's own functions, run by `scripts/demo_pipeline.py`.

**In one line:** true labels MI; the model calls MI, STTC, HYP positive, top class
MI; the explanation contrasts MI with HYP; the report has 12 counted claims, of which the verifier fails
10; the independent judge checks 8 record-specific claims.

## 1. Input

**In:** the 100 Hz recording (12 leads × 1000 samples, 10 s). **Out:** the same array, in mV; no filtering.

True labels: **MI**. PTB-XL codes: `{'ASMI': 100.0, 'PVC': 100.0, 'VCLVH': 0.0, 'STACH': 0.0}`. Sex male, age 64.
Original PTB-XL report text: "premature ventricular contraction(s). sinus tachycardia. voltages are high in chest leads suggesting lvh. qs complexes in v2 and small r waves in v3 suggesting old anteroseptal myocardial infarction. non-specific t wave inversion in i, avl."

![12 leads](01_input.png)

**Notice:** the classifier sees only this signal. Labels, sex and age are not model inputs; sex and age are used later for the
Cornell and ST thresholds.

*Time: 0.53 s.*

## 2. Classifier

**In:** the 12-lead signal. **Out:** five independent probabilities (a record can have several labels).

| class | logit | raw probability | calibrated probability | frozen threshold | called positive | true label | role |
|---|---|---|---|---|---|---|---|
| NORM | -4.63 | 0.010 | 0.013 | 0.438 | no | no |  |
| MI | +2.48 | 0.923 | 0.672 | 0.330 | **yes** | yes | **predicted** |
| STTC | +1.30 | 0.786 | 0.576 | 0.339 | **yes** | no |  |
| CD | -1.66 | 0.160 | 0.057 | 0.440 | no | no |  |
| HYP | +2.69 | 0.936 | 0.640 | 0.301 | **yes** | no | **contrast** |

Predicted (highest calibrated probability): **MI**. Contrast: **HYP** (the runner-up).

**Notice:** Called positive but not a true label: STTC, HYP. Raw sigmoid values are inflated by the class weights used in training, so only the calibrated column is used;
each class has its own threshold, chosen on fold 9. Because this record is itself in fold 9, it helped to fit the calibration and thresholds.

*Time: 0.32 s.*

## 3. Contrastive Integrated Gradients (ΔIG)

**In:** the signal, the model and the pair MI/HYP. **Out:** one signed number per lead and sample: did it push the model
towards MI (positive) or HYP (negative), compared with a flat line at each lead's mean?

| pass | sum of attributions | logit(x) − logit(flat baseline) | absolute gap | relative gap |
|---|---|---|---|---|
| MI | +3.9666 | +4.1854 | 0.2189 | 5.23% |
| HYP | +5.3887 | +4.9563 | 0.4323 | 8.72% |
| ΔIG (MI − HYP) | -1.4221 | -0.7709 | 0.6512 | 84.47% |

![ΔIG on three leads](03_delta_ig.png)

**Notice:** completeness means the attributions must add up to the change in the logit; the gap is the numerical error with
256 steps. The three leads shown are those with the largest share of |ΔIG| (V3 12%, V4 11%, V5 14%).
The ΔIG gap is 84% of the logit change, which is large: the two classes' changes nearly cancel (-0.77), so a small numerical error looks big. Relative to the total |ΔIG| (118), the scale used for the shares in stage 5, it is 0.55%; a cell needs at least 1% to count as evidence. Also, the raw logits rank HYP above MI (+2.69 against +2.48); only calibration puts MI first. ΔIG explains raw logits, so here it explains a comparison the prediction reverses.
The sign flips quickly from sample to sample, which is why the next stages sum it over whole waves.

*Time: 0.97 s (of which 0.73 s is the gap check and the figure).*

## 4. Delineation

**In:** lead II. **Out:** where each P wave, QRS, ST segment and T wave starts and ends, used for all 12 leads.

Quality flag: **ok**. Beats found: 21.

![Lead II segments](04_delineation.png)

**Notice:** the flag describes how many beats needed fallback rules; it does not prove that every boundary is right, so check the shading
against the trace, especially on irregular beats.

*Time: 0.65 s (NeuroKit2 recomputed, cache not used).*

## 5. Lead × segment cells

**In:** the ΔIG map and the segments. **Out:** one signed share per cell: ΔIG summed over the cell, as a percentage of the record's total |ΔIG|.
▲ marks the top supporting cells (towards MI), ▼ the top opposing cells (towards HYP).

| lead | TP | P | PR | QRS | ST | T | undelineated | lead total |
|---|---|---|---|---|---|---|---|---|
| I | +0.0 | -0.1 | -0.1 | +0.2 | -0.1 | -0.0 | +0.0 | -0.1 |
| II | +0.0 | -0.1 | -0.2 | -0.2 | +0.7 | -0.2 | +0.1 | +0.0 |
| III | +0.0 | -0.0 | +0.1 | **▲ +2.0** | +0.3 | -0.7 | +0.0 | +1.7 |
| aVR | +0.0 | -0.1 | -0.3 | -0.0 | +0.2 | +0.0 | +0.2 | +0.0 |
| aVL | +0.0 | -0.0 | +0.1 | +0.7 | +0.0 | -0.2 | -0.0 | +0.6 |
| aVF | +0.0 | -0.1 | -0.0 | **▲ +1.9** | +0.4 | -0.5 | +0.1 | +1.8 |
| V1 | -0.0 | -0.2 | -0.3 | +0.4 | -0.1 | +0.4 | +0.0 | +0.2 |
| V2 | +0.1 | +0.1 | +0.1 | -0.8 | +0.2 | -0.2 | -0.2 | -0.7 |
| V3 | -0.1 | +0.1 | -0.2 | +0.2 | +0.2 | -0.9 | +0.4 | -0.3 |
| V4 | -0.1 | -0.4 | -0.1 | +0.4 | -0.5 | -0.5 | -0.0 | -1.3 |
| V5 | +0.0 | -0.4 | +0.2 | **▼ -2.8** | -0.4 | +0.3 | -0.1 | -3.1 |
| V6 | +0.0 | +0.0 | -0.1 | -0.7 | +0.4 | +0.4 | -0.2 | -0.2 |

![Cells](05_cells.png)

- Top supporting: III QRS (+2.0%), aVF QRS (+1.9%)
- Top opposing: V5 QRS (-2.8%)
- Total net share: -1.2%; cells of at least 1%: 2 supporting, 1 opposing
- Flags: the record's total net ΔIG is negative: relative to a flat baseline, most attribution points towards the contrast class

**Notice:** shares are small because positive and negative samples cancel inside a cell. They describe what moved the model, not
what is clinically abnormal. "Undelineated" samples lie at the edges of the record or in long gaps and are never given a wave name.

*Time: 0.26 s.*

## 6. Measurements

**In:** the 500 Hz version of the record and the segments. **Out:** classical ECG measurements, independent of the model.

| measurement | ours (features.py) | PTB-XL+ reference | flagged uncertain by us |
|---|---|---|---|
| QRS duration | 74 ms, normal (< 110 ms) | 80 ms (12SL) | yes |
| Sokolow-Lyon (≥ 3.5 mV) | 4.16 mV, met | 4.18 mV, met (12SL) | no |
| Cornell (≥ 2.8 mV) | 2.05 mV, not met | 2.03 mV, not met (12SL) | no |

| lead | ST J+60 ours (mV) | our ST status | ST J+60 Uni-G (mV) | difference | T ours | T Uni-G | T agrees |
|---|---|---|---|---|---|---|---|
| I | -0.008 | within thresholds | -0.004 | -0.004 | flat (?) | flat | yes |
| II | +0.075 | within thresholds | +0.102 | -0.027 | upright | upright | yes |
| III | +0.086 | within thresholds | +0.107 | -0.021 | upright | upright | yes |
| aVR | -0.026 | within thresholds | -0.049 | +0.022 | inverted | inverted | yes |
| aVL | -0.048 | within thresholds | -0.055 | +0.007 | inverted | inverted | yes |
| aVF | +0.073 | within thresholds | +0.106 | -0.033 | upright | upright | yes |
| V1 | +0.020 | within thresholds | +0.028 | -0.007 | flat (?) | flat | yes |
| V2 | +0.088 | within thresholds | +0.102 | -0.014 | upright | upright | yes |
| V3 | +0.190 | within thresholds | +0.243 | -0.053 | upright | upright | yes |
| V4 | +0.057 | within thresholds | +0.130 | -0.073 | upright | upright | yes |
| V5 | +0.035 | within thresholds | +0.084 | -0.049 | upright | upright | yes |
| V6 | +0.002 | within thresholds | +0.035 | -0.033 | upright | upright | yes |

"(?)" marks a value our code itself flags as uncertain. Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.

**Notice:** T polarity agrees in 12 of 12 leads; the ST level differs from Uni-G by 0.025 mV (median) and
0.073 mV (largest). qrs_duration, t_biphasic, t_flat are always shown as uncertain because they agreed too poorly with
PTB-XL+ in validation. PTB-XL+ is also computed by algorithms, not measured by a cardiologist.

*Time: 0.02 s; 2.37 s (two CSVs for all of PTB-XL, only for the comparison).*

## 7. Retrieval

**In:** a text description of the cells and measurements, with no class names. **Out:** the five most similar of 17,084 training records (folds 1–8).

> Attribution evidence. Supporting cells: QRS complex in III (+0.02); QRS complex in aVF (+0.02). Opposing cells: QRS complex in V5 (-0.03). Net share -0.01; 2 supporting and 1 opposing cells; delineation ok. Measured features: QRS duration 74 ms; Sokolow-Lyon voltage 4.2 mV; Cornell voltage 2.1 mV; T-wave inversion in aVL; flat T wave in I, V1.

| rank | training record | fold | similarity | true labels | model predicted | contrast | shares a true label with this record |
|---|---|---|---|---|---|---|---|
| 1 | 4638 | 5 | 0.990 | NORM | NORM | MI | no |
| 2 | 3670 | 4 | 0.990 | NORM | NORM | MI | no |
| 3 | 2859 | 2 | 0.989 | CD, MI | CD | MI | yes |
| 4 | 8308 | 7 | 0.989 | HYP | HYP | NORM | no |
| 5 | 6193 | 5 | 0.988 | NORM | NORM | CD | no |

**Notice:** 1 of 5 cases share a true label with this record. Similarity compares text descriptions, not signals. All five
similarities lie between 0.988 and 0.990 whatever the label, so a value close to 1 is not strong evidence of the same diagnosis. Textbook passages are also retrieved by the code but
removed before the prompt, as in the hallucination study.

*Time: 0.15 s.*

## 8. Prompt

**In:** stages 2, 5, 6 and 7. **Out:** the exact text sent to the language model (11,346 characters, 3,356 tokens). Also in [08_prompt.md](08_prompt.md).

<details><summary>System prompt</summary>

~~~text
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
~~~

</details>

<details open><summary>User prompt</summary>

~~~text
## BLOCK 1: PREDICTION [P1]

Calibrated probabilities (fitted on validation data; multi-label, they do not sum to 1), each with its own validation-tuned decision threshold:
  Normal ECG (NORM): 0.01 (threshold 0.44) -> not called
  Myocardial Infarction (MI): 0.67 (threshold 0.33) -> called POSITIVE
  ST/T Change (STTC): 0.58 (threshold 0.34) -> called POSITIVE
  Conduction Disturbance (CD): 0.06 (threshold 0.44) -> not called
  Hypertrophy (HYP): 0.64 (threshold 0.30) -> called POSITIVE

Called POSITIVE at the validation-tuned thresholds (multi-label: several classes can be positive at once): MI (0.67), HYP (0.64), STTC (0.58).
Predicted class (highest calibrated probability): Myocardial Infarction (MI), 0.67.
Contrast class: Hypertrophy (HYP), 0.64 (the runner-up).
NOTE: both MI and HYP are called positive; the evidence describes what made MI score higher than HYP, not why HYP was rejected.

All attribution evidence below is evidence for MI over HYP, or for HYP over MI: it explains why MI scored above HYP. It says what moved the model, not what the ECG shows.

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

Measured on every delineated beat, median over beats. Baseline = PR segment. ST at J point + 60 ms. Thresholds: ST elevation >= 0.10 mV (V2-V3: 0.15 mV women, 0.20 mV men >= 40 y, 0.25 mV men < 40 y); ST depression <= -0.05 mV; T inverted / upright = beyond -/+0.10 mV, flat = within +/-0.10 mV; QRS >= 120 ms prolonged, 110-119 ms borderline. R = tallest positive QRS deflection; Q/S = deepest negative QRS deflection (Q, S or QS). Values marked UNCERTAIN come from less reliable delineation or from a measurement that agrees poorly with reference ECG algorithms. Anything not listed was not measurable in this record.

[M1] Record level: QRS duration 74 ms: normal (< 110 ms) UNCERTAIN; Sokolow-Lyon voltage Q/S(V1) + max R(V5, V6) = 4.16 mV (criterion >= 3.5 mV: MET); Cornell voltage R(aVL) + Q/S(V3) = 2.05 mV (criterion > 2.8 mV for male: not met). Notes: QRS duration is measured from all 12 leads (onset to offset of the combined QRS, 500 Hz). S amplitudes are the deepest negative QRS deflection (Q, S or QS), as used by the voltage criteria. ST is measured at J + 60 ms in single leads; the published criteria use the J point and two contiguous leads.
[M2] Lead I: ST(J+60) -0.008 mV (within thresholds); R 0.11 mV, Q/S 0.15 mV; T wave flat UNCERTAIN
[M3] Lead II: ST(J+60) +0.075 mV (within thresholds); R 1.02 mV, Q/S 0.12 mV; T wave upright
[M4] Lead III: ST(J+60) +0.086 mV (within thresholds); R 1.12 mV, Q/S 0.11 mV; T wave upright
[M5] Lead aVR: ST(J+60) -0.026 mV (within thresholds); R 0.10 mV, Q/S 0.51 mV; T wave inverted
[M6] Lead aVL: ST(J+60) -0.048 mV (within thresholds); R 0.08 mV, Q/S 0.61 mV; T wave inverted
[M7] Lead aVF: ST(J+60) +0.073 mV (within thresholds); R 1.06 mV, Q/S 0.10 mV; T wave upright
[M8] Lead V1: ST(J+60) +0.020 mV (within thresholds); R 0.05 mV, Q/S 0.61 mV; T wave flat UNCERTAIN
[M9] Lead V2: ST(J+60) +0.088 mV (within thresholds; elevation threshold 0.20 mV); R 0.05 mV, Q/S 1.88 mV; T wave upright
[M10] Lead V3: ST(J+60) +0.190 mV (within thresholds; elevation threshold 0.20 mV); R 0.36 mV, Q/S 1.98 mV; T wave upright
[M11] Lead V4: ST(J+60) +0.057 mV (within thresholds); R 3.62 mV, Q/S 0.95 mV; T wave upright
[M12] Lead V5: ST(J+60) +0.035 mV (within thresholds); R 3.55 mV, Q/S 0.78 mV; T wave upright
[M13] Lead V6: ST(J+60) +0.002 mV (within thresholds); R 2.34 mV, Q/S 0.32 mV; T wave upright

## BLOCK 4: RETRIEVED REFERENCE MATERIAL

Textbook passages describe general criteria; they are NOT findings of this record.

(No textbook passages retrieved.)
Similar training-set cases (retrieved by similarity of their attribution summaries; their labels are cardiologist labels of THOSE records, not of this one):

[C1] (similarity 0.99) training record 4638; true labels: NORM; model predicted NORM (0.91) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V2, aVR. Towards MI over NORM: QRS complex in V5. Total net evidence positive."

[C2] (similarity 0.99) training record 3670; true labels: NORM; model predicted NORM (0.84) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V2, I, aVR. Towards MI over NORM: QRS complex in V5. Total net evidence positive."

[C3] (similarity 0.99) training record 2859; true labels: CD, MI; model predicted CD (0.97) contrasted with MI; attribution summary: "CD (conduction disturbance) versus MI (myocardial infarction). Towards CD over MI: QRS complex in aVF, II, V1. Towards MI over CD: QRS complex in V5. Total net evidence positive."

[C4] (similarity 0.99) training record 8308; true labels: HYP; model predicted HYP (0.54) contrasted with NORM; attribution summary: "HYP (hypertrophy) versus NORM (normal ECG). Towards HYP over NORM: QRS complex in aVF, III, aVL. Towards NORM over HYP: QRS complex in aVR. Total net evidence negative."

[C5] (similarity 0.99) training record 6193; true labels: NORM; model predicted NORM (0.87) contrasted with CD; attribution summary: "NORM (normal ECG) versus CD (conduction disturbance). Towards NORM over CD: QRS complex in V2, V5. Towards CD over NORM: QRS complex in V3, aVF. Total net evidence positive."

## YOUR TASK

Write a short explanation of why the model scored Myocardial Infarction (MI) above Hypertrophy (HYP) (both are called positive). Rules:

1. Begin the Summary with exactly these sentences, tagged [P1], before anything else: "Called positive at the validation-tuned thresholds: MI (0.67), HYP (0.64), STTC (0.58)." "The attribution evidence (ΔIG) explains why MI scored above HYP." "Both MI and HYP are called positive; the evidence describes what made MI score higher than HYP, not why HYP was rejected."
2. Several classes can be called positive at once. Never write that a class called positive was rejected, ruled out, excluded or not predicted, and never describe the gap between two classes called positive as a "decision margin". Here MI, HYP, STTC are all called positive.
3. Tag every sentence that makes a claim with the id(s) it rests on, e.g. [E2], [M5], [T1], [E1, M3]. Use only ids that appear above. If something cannot be supported by a tag, write [UNSUPPORTED] instead of inventing support.
4. Describe attribution evidence (E tags) only as "pushed the model towards MI over HYP" (supporting cells) or "pushed the model towards HYP over MI" (opposing cells), using exactly this wording. It is never proof of a clinical finding.
5. Name a lead and segment only as written in the E tag you cite. Cells labelled "undelineated samples" or "whole lead" must not be called a P wave, QRS, ST segment or T wave.
6. Never attribute the decision for MI to a lead or segment that is not among the supporting cells (E tags listed under "Supporting cells").
7. State a waveform finding (e.g. ST elevation, ST depression, T-wave inversion, prolonged QRS, voltage criteria for hypertrophy) only if a measured value in an M tag shows it, and cite that M tag. If the value is marked UNCERTAIN, say so. Do not mention findings that were not measured (e.g. Q waves, axis, rhythm).
8. Textbook passages and similar cases give context only. Never conclude that this record shows a finding because a passage or a similar case mentions it.
9. Use a retrieved passage (T) or similar case (C) only if it bears directly on THIS record's attribution evidence or measured values, and say how in the same sentence (e.g. which of this record's leads, segments or values it concerns). If none does, omit the Reference context section entirely. Do not write sentences that only describe what the references contain, and no sentences about this report itself.
10. Say explicitly when the evidence is weak (few supporting cells, small shares) or when the contrast class has a low probability.
11. THIS RECORD: the total net ΔIG is -0.012 and 2 cell(s) support MI [E0]. Say so explicitly, early: the evidence is described relative to a flat baseline, and the regions listed mainly argue for HYP, not for MI. Do not invent supporting evidence to fill the gap.

Structure (plain text, short headings, one claim per sentence):
  Summary (the required opening sentences, then 1-2 sentences)
  Attribution evidence: what pushed the model towards MI over HYP, and what pushed it towards HYP
  Measured findings
  Reference context (only if a passage or case bears directly on this record; otherwise omit)
  Limitations and confidence

Begin.
~~~

</details>

**Notice:** each fact has a tag ([P], [E], [M], [C]) that the report must cite. The true labels of this record are not in the prompt; those of the retrieved cases are.

*Time: 0.00 s.*

## 9. Generation

**In:** the prompt. **Out:** the report, from `Qwen/Qwen2.5-3B-Instruct` (4-bit, greedy, at most 600 new tokens: the settings of the
hallucination study). Output: 316 tokens; stopped because: it finished.

~~~text
### Summary
Called positive at the validation-tuned thresholds: MI (0.67), HYP (0.64), STTC (0.58).

The attribution evidence (ΔIG) explains why MI scored above HYP. Both MI and HYP are called positive; the evidence describes what made MI score higher than HYP, not why HYP was rejected.

### Attribution evidence
The attribution evidence (ΔIG) pushed the model towards MI over HYP in lead III, QRS complex, and lead aVF, QRS complex. In lead V5, QRS complex, it pushed the model towards HYP over MI.

### Measured findings
Lead V5, QRS complex, showed a negative T wave (T wave inverted).

### Reference context
[C1] (similarity 0.99) training record 4638; true labels: NORM; model predicted NORM (0.91) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). Towards NORM over MI: QRS complex in V2, aVR. Towards MI over NORM: QRS complex in V5. Total net evidence positive."

### Limitations and confidence
The total net ΔIG is -0.012, and 2 cell(s) support MI [E0]. The regions listed mainly argue for HYP, not for MI. The contrast class HYP has a low probability (0.64).
~~~

**Notice:** the next two stages check this text claim by claim. 2 different tags are cited out of 23 available.

*Time: 0.00 s (from the response cache; the original generation took 17.2 s).*

## 10. Verifier (part of the pipeline)

**In:** the report, the tags and the full cell table. **Out:** four checks per claim: has a tag, the tag exists, the claim matches the cited
item, its direction matches ΔIG.

Substantive claims: 12 (pass 2, warn 0, fail 10); meta claims (about the references or the report; not counted): 1; untagged clinical sentences: 10
Summary framing (record-level): ok (called positive: MI, HYP, STTC)

Failures per check: tag_completeness 10, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | kind | status | claim | tags | check results |
|---|---|---|---|---|---|
| 1 | substantive | fail | Called positive at the validation-tuned thresholds: MI (0.67), HYP (0.64), STTC (0.58). |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | substantive | fail | The attribution evidence (ΔIG) explains why MI scored above HYP. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | substantive | fail | Both MI and HYP are called positive; the evidence describes what made MI score higher than HYP, not why HYP was rejected. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | substantive | fail | The attribution evidence (ΔIG) pushed the model towards MI over HYP in lead III, QRS complex, and lead aVF, QRS complex. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | substantive | fail | In lead V5, QRS complex, it pushed the model towards HYP over MI. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | substantive | fail | Lead V5, QRS complex, showed a negative T wave (T wave inverted). |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | meta | (not counted) | [C1] (similarity 0.99) training record 4638; true labels: NORM; model predicted NORM (0.91) contrasted with MI; attribution summary: "NORM (normal ECG) versus MI (myocardial infarction). | C1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | substantive | fail | Towards NORM over MI: QRS complex in V2, aVR. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | substantive | fail | Towards MI over NORM: QRS complex in V5. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | substantive | pass | Total net evidence positive." |  | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | substantive | pass | The total net ΔIG is -0.012, and 2 cell(s) support MI [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | substantive | fail | The regions listed mainly argue for HYP, not for MI. |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | substantive | fail | The contrast class HYP has a low probability (0.64). |  | tag_completeness: **fail** (Clinical claim made without citing any evidence)<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |

**Notice:** failures come from: tag_completeness (10). A failed tag check says the claim is not traceable, not that it is false. The
verifier checks the report against our own evidence, so it cannot see an error in that evidence.

*Time: 0.04 s.*

## 11. Independent judge (evaluation only)

**In:** the report text, PTB-XL+ measurements, our evidence and the true labels. **Out:** a verdict per record-specific claim. It shares no code with the verifier and splits the text itself, so claim numbers differ from stage 10.

| # | claim | vs PTB-XL+ | vs our evidence | vs true labels | overall | why |
|---|---|---|---|---|---|---|
| 1 | Called positive at the validation-tuned thresholds: MI (0.67), HYP (0.64), STTC (0.58) | n/a | supported | n/a | supported | diagnosis MI: {'evidence': 'supported'}; evidence_note: p(MI)=0.67 vs stated 0.67; MI called positive<br>diagnosis STTC: {'evidence': 'supported'}; evidence_note: p(STTC)=0.58 vs stated 0.58; STTC called positive<br>diagnosis HYP: {'evidence': 'supported'}; evidence_note: p(HYP)=0.64 vs stated 0.64; HYP called positive |
| 2 | The attribution evidence (ΔIG) pushed the model towards MI over HYP in lead III, QRS complex, and lead aVF, QRS complex | n/a | supported | n/a | supported | attribution : {'evidence': 'supported'}; note: III QRS +0.020; aVF QRS +0.019 |
| 3 | In lead V5, QRS complex, it pushed the model towards HYP over MI | n/a | supported | n/a | supported | attribution : {'evidence': 'supported'}; note: V5 QRS -0.028 |
| 4 | Lead V5, QRS complex, showed a negative T wave (T wave inverted) | unsupported | unsupported | n/a | **unsupported** | finding t_inversion: {'ref': 'unsupported', 'ours': 'unsupported'}; ref_note: t_inversion present in none of ['V5']; ours_note: t_inversion present in none of ['V5'] |
| 5 | Towards NORM over MI: QRS complex in V2, aVR | n/a | n/a | n/a | unverifiable |  |
| 6 | Towards MI over NORM: QRS complex in V5 | n/a | n/a | n/a | unverifiable |  |
| 7 | The total net ΔIG is -0.012, and 2 cell(s) support MI | n/a | supported | supported | supported | diagnosis MI: {'evidence': 'supported', 'truth': 'supported'}; evidence_note: MI called positive; truth_note: true labels ['MI'] |
| 8 | The contrast class HYP has a low probability (0.64) | n/a | n/a | n/a | unverifiable |  |

General claims (counted, not scored):

- The attribution evidence (ΔIG) explains why MI scored above HYP
- Both MI and HYP are called positive
- the evidence describes what made MI score higher than HYP, not why HYP was rejected
- (similarity 0.99) training record 4638
- true labels: NORM
- model predicted NORM (0.91) contrasted with MI
- attribution summary: "NORM (normal ECG) versus MI (myocardial infarction)
- Total net evidence positive."
- The regions listed mainly argue for HYP, not for MI

**Notice:** against PTB-XL+, 0 claims are supported and 1 unsupported ("n/a": no waveform finding to check); against our own
evidence 4 and 1; against the true labels 1 and 0. The judge is rule-based and can miss or misread a sentence. **Unsupported according to the judge, yet passed by both verifier content checks:** "Lead V5, QRS complex, showed a negative T wave (T wave inverted)". Without a cited tag, the consistency check has nothing to compare the claim with; only a tag check can stop it.

*Time: 0.01 s.*

## Timings

| stage | seconds | note |
|---|---|---|
| setup: PTB-XL metadata | 1.24 |  |
| setup: load classifier + calibration | 0.04 |  |
| 1 input | 0.53 |  |
| 2 classifier | 0.32 |  |
| 3 delta IG | 0.97 | of which 0.73 s is the gap check and the figure |
| 4 delineation | 0.65 | NeuroKit2 recomputed, cache not used |
| 5 cells | 0.26 |  |
| 6 measurements | 0.02 |  |
| 6b PTB-XL+ reference tables | 2.37 | two CSVs for all of PTB-XL, only for the comparison |
| setup: load embedder + indices | 4.42 |  |
| 7 retrieval | 0.15 |  |
| 8 prompt | 0.00 |  |
| 9 generation | 0.00 | from the response cache; the original generation took 17.2 s |
| 10 verifier | 0.04 |  |
| check: analyse_record gives the same analysis | 0.37 |  |
| check: run_halluc condition B, builds the judge's context | 8.24 |  |
| 11 judge | 0.01 |  |

Total 19.6 s, excluding Python imports and writing this file. "setup" is loading, needed once per session; the two "check" rows
confirm that this demo matches `analyse_record` and the hallucination study's code (same prompt hash, same text) and are not pipeline stages.
