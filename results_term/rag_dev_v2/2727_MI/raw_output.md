<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
The model predicted Myocardial Infarction (MI) with a calibrated probability of 0.67, closely followed by Hypertrophy (HYP) at 0.64 [P1]. Early evaluation shows the total net attribution evidence is negative (-0.012), with only 2 cells supporting MI over HYP relative to a flat baseline [E0].

Attribution evidence
Lead III, QRS complex pushed the model towards MI over HYP [E1].
Lead aVF, QRS complex pushed the model towards MI over HYP [E2].
Lead V5, QRS complex pushed the model towards HYP over MI [E3].
The total net attribution is negative (-0.012), indicating that relative to a flat baseline, overall attribution pushed the model towards HYP rather than MI [E0].

Measured findings
The QRS duration is normal at 90 ms [M1].
Neither Sokolow-Lyon voltage (3.31 mV) nor Cornell voltage (2.03 mV) criteria for hypertrophy are met [M1].
ST-segment measurements in all leads are within normal thresholds, including lead V3 ST level at +0.19 mV against a threshold of 0.20 mV [M2-M13].
T waves are inverted in lead aVR [M5] and lead aVL [M6].
T waves are flat in lead I [M2] and lead V1 [M8].
T waves are upright in lead II [M3], lead III [M4], lead aVF [M7], lead V2 [M9], lead V3 [M10], lead V4 [M11], lead V5 [M12], and lead V6 [M13].

Reference context
Textbook references describe localization of coronary territories [T1], secondary ST-T changes in LBBB [T2], right ventricular infarction [T3], pathological Q wave definitions [T4], and the evolution of MI ST-T changes [T5].
Similar training cases present historical comparisons where the model evaluated MI against HYP [C1, C2, C3, C4, C5].

Limitations and confidence
The calibrated probability for MI (0.67) is only slightly above the contrast class HYP (0.64) [P1].
Attribution evidence for MI is weak, containing only two supporting cells with small positive shares [E0, E1, E2].
Because total net attribution is negative, relative to a flat baseline the overall signal pushed the model more towards HYP than MI [E0].
