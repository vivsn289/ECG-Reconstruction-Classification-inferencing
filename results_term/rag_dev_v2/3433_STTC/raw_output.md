<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
The model predicted ST/T Change (STTC) with a calibrated probability of 0.96, while the contrast class Conduction Disturbance (CD) had a low calibrated probability of 0.14 [P1]. Relative to a flat baseline, the total net ΔIG share is -0.031, with only 3 cells supporting STTC; most attributed regions pushed the model towards CD rather than STTC [E0].

Attribution evidence
The QRS complex in Lead V2 pushed the model towards STTC over CD [E1].
The QRS complex in Lead I pushed the model towards STTC over CD [E2].
The QRS complex in Lead aVL pushed the model towards STTC over CD [E3].
The QRS complex in Lead aVR pushed the model towards CD over STTC [E4].
The QRS complex in Lead V1 pushed the model towards CD over STTC [E5].
The QRS complex in Lead V4 pushed the model towards CD over STTC [E6].
The QRS complex in Lead V3 pushed the model towards CD over STTC [E7].
The QRS complex in Lead V5 pushed the model towards CD over STTC [E8].

Measured findings
The record-level QRS duration was measured at 95 ms, which is within the normal range [M1].
Voltage criteria for hypertrophy were not met, with Sokolow-Lyon at 2.28 mV and Cornell at 1.37 mV [M1].
ST-segment levels at J+60 ms were within normal thresholds in all leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13].
T waves were measured as flat in Lead I [M2], Lead II [M3], Lead III [M4], Lead aVR [M5], Lead aVL [M6], Lead aVF [M7], Lead V1 [M8], Lead V2 [M9], Lead V3 [M10], Lead V4 [M11], Lead V5 [M12], and Lead V6 [M13].

Reference context
Retrieved textbook passages describe general definitions for normal QRS duration [T2] and conduction disturbances including LBBB [T1], IVCD [T3], first-degree AV block [T4], and RBBB [T5].
Similar training cases showed matching attribution patterns with negative net evidence in records where STTC was predicted over CD [C1, C2, C3, C4, C5].

Limitations and confidence
The model's attribution evidence towards STTC over CD is weak and mixed, given that the net ΔIG is negative (-0.031) and supported by only 3 cells [E0].
The contrast class CD has a low calibrated probability of 0.14, well below its decision threshold of 0.44 [P1].
