<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
Called positive at the validation-tuned thresholds: CD (0.98) [P1]. The attribution evidence (ΔIG) explains why CD scored above NORM [P1]. The model predicted Conduction Disturbance (CD) with a calibrated probability of 0.98, whereas Normal ECG (NORM) scored 0.01 [P1]. The net attribution evidence pushing the model towards CD over NORM is weak, with a total net ΔIG share of +0.058 [E0].

Attribution evidence
Lead V1, QRS complex pushed the model towards CD over NORM (signed share +0.022) [E1].
Lead V2, QRS complex pushed the model towards CD over NORM (signed share +0.019) [E2].
Lead V3, ST segment pushed the model towards CD over NORM (signed share +0.012) [E3].
No cells pushed the model towards NORM over CD [E0].

Measured findings
The record exhibits a prolonged QRS duration of 151 ms, which is marked UNCERTAIN [M1].
Cornell voltage criterion for female left ventricular hypertrophy is MET at 2.99 mV, while the Sokolow-Lyon voltage criterion is not met at 2.27 mV [M1].
ST-segment elevation is present in lead III (+0.147 mV) [M4], lead V1 (+0.345 mV) [M8], lead V2 (+0.529 mV) [M9], lead V3 (+0.439 mV) [M10], and lead V4 (+0.185 mV) [M11].
ST-segment depression is present in lead I (-0.140 mV) [M2] and lead aVL (-0.141 mV) [M6].
The T wave is inverted in lead aVR [M5] and lead aVL [M6], upright in leads II [M3], III [M4], aVF [M7], V1 [M8], V2 [M9], V3 [M10], V4 [M11], V5 [M12], and V6 [M13], and biphasic (marked UNCERTAIN) in lead I [M2].

Reference context
Textbook passage [T1] notes that QRS widening beyond 120 ms raises suspicion for bundle branch block or conduction disturbance, bearing directly on the record's measured QRS duration of 151 ms [M1, T1].
Textbook passage [T2] describes intraventricular conduction delay associated with QRS prolongation beyond 110 ms, which relates directly to the measured QRS duration of 151 ms [M1, T2].
Similar training cases [C1] and [C5] also showed attribution in lead V1, QRS complex [E1] and lead V2, QRS complex [E2] pushing the model towards CD over NORM [C1, C5, E1, E2].

Limitations and confidence
 peak contrast probability for NORM is low (0.01), indicating that the model did not seriously consider NORM as a candidate class [P1, E0].
Attribution evidence is weak, consisting of only three supporting cells and a total net ΔIG share of +0.058 [E0].
The measured QRS duration of 151 ms is marked UNCERTAIN [M1].
