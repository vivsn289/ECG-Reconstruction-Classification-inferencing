<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
Called positive at the validation-tuned thresholds: CD (0.69) [P1]. The attribution evidence (ΔIG) explains why CD scored above NORM [P1]. The model's score for CD over NORM was supported primarily by QRS complexes in the inferior and high lateral leads and the ST segment in lead V6 [E1, E2, E3, E4].

Attribution evidence
Lead aVF, QRS complex pushed the model towards CD over NORM [E1].
Lead III, QRS complex pushed the model towards CD over NORM [E2].
Lead aVL, QRS complex pushed the model towards CD over NORM [E3].
Lead V6, ST segment pushed the model towards CD over NORM [E4].
Lead aVL, undelineated samples pushed the model towards CD over NORM [E5].
Lead aVR, QRS complex pushed the model towards NORM over CD [E6].
Lead V3, QRS complex pushed the model towards NORM over CD [E7].
Lead V1, QRS complex pushed the model towards NORM over CD [E8].
Lead I, QRS complex pushed the model towards NORM over CD [E9].

Measured findings
The measured QRS duration is 86 ms, categorized as normal (< 110 ms), though marked UNCERTAIN [M1].
The Cornell voltage criterion is MET at 2.95 mV [M1].
The Sokolow-Lyon voltage criterion is not met [M1].
ST-segment levels across all measured leads are within standard thresholds [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13].
T-wave polarity is inverted in lead aVR [M5], flat UNCERTAIN in lead III [M4] and lead V1 [M8], and upright in leads I, II, aVL, aVF, and V2 through V6 [M2, M3, M6, M7, M9, M10, M11, M12, M13].

Reference context
Textbook reference material defines a normal QRS duration as under 120 ms, which relates to the record's measured QRS duration of 86 ms [M1, T1].
A similar training record also featured attribution where the QRS complex in lead aVF, lead III, and lead aVL pushed the model towards CD over NORM [E1, E2, E3, C2].

Limitations and confidence
The overall net attribution evidence is weak, with a net ΔIG share of +0.016 and low individual cell shares [E0].
The contrast class NORM had a low calibrated probability of 0.30 [P1].
The measured QRS duration carries an UNCERTAIN designation [M1].
