<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
No class is called positive at its validation-tuned threshold; the highest probability is NORM (0.40). [P1] The attribution evidence (ΔIG) explains why NORM scored above MI. [P1] The contrast class MI scored a low calibrated probability of 0.30, and neither class met its threshold for a positive call [P1]. Net attribution evidence favoring NORM over MI is very weak, with a net share of +0.023 [E0].

Attribution evidence
The cells that pushed the model towards NORM over MI were Lead aVR, QRS complex [E1], Lead II, QRS complex [E2], Lead aVF, QRS complex [E3], Lead V6, QRS complex [E4], and Lead V2, undelineated samples [E5].
The cells that pushed the model towards MI over NORM were Lead V4, QRS complex [E6], Lead V3, QRS complex [E7], Lead V2, QRS complex [E8], Lead aVL, QRS complex [E9], and Lead III, QRS complex [E10].
Overall attribution evidence is weak and conflicting, with supporting cells summing to a share of +0.133 and opposing cells summing to -0.153 [E0].

Measured findings
Overall QRS duration is 88 ms (normal), though this measurement is marked UNCERTAIN [M1].
Sokolow-Lyon (1.36 mV) and Cornell (1.59 mV) voltage criteria for hypertrophy are not met [M1].
ST depression is present in Lead I (-0.051 mV) [M2] and Lead aVL (-0.068 mV) [M6].
T-wave polarity is flat in Lead aVL [M6] and Lead V1 [M8], but both measurements are UNCERTAIN [M6, M8].
ST levels in Leads II, III, aVR, aVF, V1, V2, V3, V4, V5, and V6 remain within normal defined thresholds [M3, M4, M5, M7, M8, M9, M10, M11, M12, M13].

Reference context
Retrieved training cases [C1], [C2], and [C3] display a matching attribution pattern, where QRS complexes in Lead aVR, Lead II, and Lead V6 pushed the model towards NORM over MI, while QRS complexes in Lead V3, Lead V4, and Lead aVL pushed the model towards MI over NORM [C1, C2, C3, E1, E2, E4, E6, E7, E9].

Limitations and confidence
No positive class was predicted because NORM (0.40) and MI (0.30) both fell below their decision thresholds of 0.44 and 0.33 [P1].
Attribution evidence is weak and mixed across different QRS lead segments [E0].
Signal measurements for QRS duration and T-wave flatness in Lead aVL and Lead V1 are UNCERTAIN [M1, M6, M8].
