<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

### Summary
The model predicted Hypertrophy (HYP) with a calibrated probability of 0.86, compared to the contrast class ST/T Change (STTC) at 0.79 [P1]. Model attribution was driven by QRS complex segments across several leads pushing the model towards HYP over STTC [E0, E1, E2, E3, E4, E5].

### Attribution evidence
The total net attribution share supported HYP over STTC with a net share of +0.198 across 9 supporting cells [E0]. 

* Lead I, QRS complex pushed the model towards HYP over STTC [E1].
* Lead III, QRS complex pushed the model towards HYP over STTC [E2].
* Lead V2, QRS complex pushed the model towards HYP over STTC [E3].
* Lead aVR, QRS complex pushed the model towards HYP over STTC [E4].
* Lead aVF, QRS complex pushed the model towards HYP over STTC [E5].

No individual cells reached the threshold to push the model towards STTC over HYP [E0].

### Measured findings
Record-level measurements show a prolonged QRS duration of 120 ms [M1]. The female Cornell voltage criterion for hypertrophy is met at 2.87 mV, whereas the Sokolow-Lyon voltage criterion is not met at 3.01 mV [M1]. 

ST-segment depression is present in Lead I (-0.09 mV), Lead II (-0.06 mV), Lead aVL (-0.06 mV), and Lead V5 (-0.06 mV) [M2, M3, M6, M12]. T-wave polarity determinations are marked UNCERTAIN across all leads, including inverted in Lead I [M2], upright in Lead aVR [M5], and flat in Leads II, III, aVL, aVF, V1, V2, V3, V4, V5, and V6 [M3, M4, M6, M7, M8, M9, M10, M11, M12, M13].

### Reference context
Reference text describes QRS widening beyond 120 ms as delayed conduction [T1, T4] and notes that repolarization changes from left ventricular hypertrophy strain can produce secondary ST-T changes [T1, T5]. Retrieved training cases with similar attributions were predicted as HYP over STTC primarily through QRS complex features [C1, C2, C3, C4, C5].

### Limitations and confidence
The contrast class STTC has a high calibrated probability of 0.79, indicating a close decision relative to the predicted class HYP (0.86) [P1]. The net attribution share supporting HYP over STTC is modest (+0.198) [E0]. Additionally, all T-wave morphology measurements are marked UNCERTAIN due to signal delineation limitations [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13].
