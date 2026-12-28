<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

### Summary
Called positive at the validation-tuned thresholds: STTC (0.88), HYP (0.86), MI (0.82). [P1]
The attribution evidence (ΔIG) explains why STTC scored above HYP. [P1]
Both STTC and HYP are called positive; the evidence describes what made STTC score higher than HYP, not why HYP was rejected. [P1]
Relative to a flat baseline, the record's total net ΔIG share is -0.131, meaning that overall attribution points towards HYP over STTC [E0].
Only 3 cells pushed the model towards STTC over HYP, indicating very weak supporting evidence for STTC over HYP [E0].

### Attribution evidence
The total net ΔIG is -0.131 and only 3 cells support STTC over HYP, meaning the attribution regions mainly pushed the model towards HYP [E0].
Lead V3, ST segment pushed the model towards STTC over HYP (signed share +0.016) [E1].
Lead V2, undelineated samples pushed the model towards STTC over HYP (signed share +0.010) [E2].
Lead V3, QRS complex pushed the model towards STTC over HYP (signed share +0.010) [E3].
Lead V2, QRS complex pushed the model towards HYP over STTC (signed share -0.074) [E4].
Lead V1, QRS complex pushed the model towards HYP over STTC (signed share -0.048) [E5].
Lead V5, QRS complex pushed the model towards HYP over STTC (signed share -0.018) [E6].

### Measured findings
Sokolow-Lyon voltage criterion (3.90 mV) and Cornell voltage criterion (4.38 mV) for hypertrophy are both met [M1].
QRS duration is measured at 96 ms, which is normal (< 110 ms), though this measurement is UNCERTAIN [M1].
ST elevation is present in Lead V1 (+0.132 mV), Lead V2 (+0.368 mV), and Lead V3 (+0.363 mV) [M8, M9, M10].
ST depression is present in Lead I (-0.072 mV), Lead aVL (-0.058 mV), Lead V4 (-0.058 mV), Lead V5 (-0.142 mV), and Lead V6 (-0.131 mV) [M2, M6, M11, M12, M13].
T waves are inverted in Lead aVL, Lead V5, and Lead V6 [M6, M12, M13].
T waves are upright in Lead III, Lead V1, Lead V2, and Lead V3 [M4, M8, M9, M10].
T-wave polarity is classified as flat but UNCERTAIN in Lead I, Lead II, Lead aVR, Lead aVF, and Lead V4 [M2, M3, M5, M7, M11].

### Reference context
Textbook passage T1 describes how LVH strain pattern features ST depression and T-wave inversions in lateral leads alongside hypertrophy voltage criteria, directly matching the ST depression and T-wave inversions measured in leads V5 and V6 and the met Sokolow-Lyon and Cornell criteria [M1, M12, M13, T1].
Similar training cases C2, C3, and C4 illustrate a pattern where Lead V3, ST segment pushed the model towards STTC over HYP despite an overall negative total net ΔIG share [E0, E1, C2, C3, C4].

### Limitations and confidence
The model assigned high calibrated probabilities to both STTC (0.88) and HYP (0.86) [P1].
Attribution evidence for STTC scoring higher than HYP is weak, consisting of only 3 supporting cells and a net negative ΔIG share (-0.131) [E0, E1, E2, E3].
QRS duration (96 ms) and T-wave polarity in leads I, II, aVR, aVF, and V4 are marked UNCERTAIN [M1, M2, M3, M5, M7, M11].
