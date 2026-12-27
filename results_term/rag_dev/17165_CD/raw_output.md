<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
The model predicted Conduction Disturbance (CD) with a calibrated probability of 0.98 over the contrast class Hypertrophy (HYP) at 0.58 [P1]. 
The overall net attribution evidence pushing the model towards CD over HYP was weak, with a net ΔIG share of +0.045 [E0].

Attribution evidence
Lead V6, ST segment pushed the model towards CD over HYP [E1].
Lead V6, undelineated samples pushed the model towards CD over HYP [E2].
Lead V4, ST segment pushed the model towards CD over HYP [E3].
Lead I, QRS complex pushed the model towards HYP over CD [E4].
Lead V1, ST segment pushed the model towards HYP over CD [E5].

Measured findings
Record-level QRS duration was 70 ms, which is within the normal range [M1].
Neither Sokolow-Lyon nor Cornell voltage criteria for hypertrophy were met [M1].
ST-segment levels were within normal thresholds in all leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13].
T waves were inverted in lead III [M4], lead aVR [M5], and lead V1 [M8]; flat in lead aVF [M7]; and upright in lead I [M2], lead II [M3], lead aVL [M6], lead V2 [M9], lead V3 [M10], lead V4 [M11], lead V5 [M12], and lead V6 [M13].

Reference context
Textbook reference material describes nonspecific intraventricular conduction delay as QRS widening beyond 110 ms [T1] and normal QRS duration as under 120 ms [T2].
In retrieved training record 45, which carried true labels for both CD and HYP, the model similarly predicted CD over HYP [C1].

Limitations and confidence
The attribution evidence favoring CD over HYP is weak, consisting of only three supporting cells and a low total net ΔIG share of +0.045 [E0].
The contrast class HYP maintains a high calibrated probability of 0.58, indicating substantial competing model output for hypertrophy [P1].
Although CD is predicted with a probability of 0.98 [P1], the measured QRS duration is normal at 70 ms [M1].
