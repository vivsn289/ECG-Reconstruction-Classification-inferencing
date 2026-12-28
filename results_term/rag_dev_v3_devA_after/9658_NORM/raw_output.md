<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
Called positive at the validation-tuned thresholds: NORM (0.74). [P1]
The attribution evidence (ΔIG) explains why NORM scored above MI. [P1]
The model predicted NORM with a calibrated probability of 0.74, while the runner-up class MI received a probability of 0.20. [P1]

Attribution evidence
Lead aVR, QRS complex pushed the model towards NORM over MI. [E1]
Lead II, QRS complex pushed the model towards NORM over MI. [E2]
Lead V3, undelineated samples pushed the model towards NORM over MI. [E3]
Lead aVR, T wave pushed the model towards NORM over MI. [E4]
Lead V6, QRS complex pushed the model towards NORM over MI. [E5]
Lead V2, T wave pushed the model towards MI over NORM. [E6]
Lead V4, QRS complex pushed the model towards MI over NORM. [E7]
Lead V3, T wave pushed the model towards MI over NORM. [E8]
Lead aVL, QRS complex pushed the model towards MI over NORM. [E9]

Measured findings
Lead V4 demonstrates ST elevation of +0.106 mV at J+60 ms. [M11]
Lead V2 (+0.199 mV) and Lead V3 (+0.145 mV) show ST levels within their respective elevation thresholds. [M9, M10]
T-wave polarity is upright in leads I, II, aVL, V2, V3, V4, V5, and V6, inverted in leads III and aVR, and flat UNCERTAIN in leads aVF and V1. [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]
The record QRS duration is 79 ms, classified as normal UNCERTAIN. [M1]
Neither Sokolow-Lyon nor Cornell voltage criteria for hypertrophy are met. [M1]

Reference context
A similar training record (C1) exhibits a comparable attribution pattern where Lead aVR, QRS complex, Lead II, QRS complex, and Lead aVR, T wave pushed the model towards NORM over MI. [C1, E1, E2, E4]

Limitations and confidence
The contrast class MI scored a low probability of 0.20. [P1]
The overall net attribution evidence favoring NORM over MI is weak, with a total net ΔIG share of +0.051. [E0]
QRS duration and the T-wave polarities in leads aVF and V1 are marked UNCERTAIN. [M1, M7, M8]
