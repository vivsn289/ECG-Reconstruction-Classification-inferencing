<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
The model predicted Normal ECG (NORM) with a calibrated probability of 0.98, while Myocardial Infarction (MI) received a probability of 0.00 [P1]. 

Attribution evidence
The QRS complex in Lead aVR pushed the model towards NORM over MI [E1].
The QRS complex in Lead II pushed the model towards NORM over MI [E2].
The QRS complex in Lead V6 pushed the model towards NORM over MI [E3].
The T wave in Lead aVR pushed the model towards NORM over MI [E4].
The QRS complex in Lead aVF pushed the model towards NORM over MI [E5].
The QRS complex in Lead V4 pushed the model towards MI over NORM [E6].
The QRS complex in Lead V3 pushed the model towards MI over NORM [E7].
The QRS complex in Lead V2 pushed the model towards MI over NORM [E8].
The QRS complex in Lead aVL pushed the model towards MI over NORM [E9].
The QRS complex in Lead V1 pushed the model towards MI over NORM [E10].

Measured findings
Record measurements show a prolonged QRS duration of 135 ms [M1].
Sokolow-Lyon and Cornell voltage criteria for hypertrophy were not met [M1].
ST elevation is present in Lead V1 (+0.11 mV) [M8] and Lead V2 (+0.23 mV) [M9].
ST levels are within normal thresholds in Lead I [M2], Lead II [M3], Lead III [M4], Lead aVR [M5], Lead aVL [M6], Lead aVF [M7], Lead V3 [M10], Lead V4 [M11], Lead V5 [M12], and Lead V6 [M13].
T waves are upright in Lead I [M2], Lead II [M3], Lead aVL [M6], Lead V2 [M9], Lead V3 [M10], Lead V4 [M11], Lead V5 [M12], and Lead V6 [M13]; flat in Lead III [M4], Lead aVF [M7], and Lead V1 [M8]; and inverted in Lead aVR [M5].

Reference context
Retrieved textbook references outline general electrocardiographic concepts regarding conduction disturbances [T1], Q wave criteria [T2, T5], coronary territory mapping [T3], and MI evolution [T4].
Similar training cases displaying this attribution pattern were verified NORM cases in the reference dataset [C1, C2, C3, C4, C5].

Limitations and confidence
The contrast class probability for MI is 0.00, indicating the model did not seriously consider MI [P1, E0].
Lead II delineation boundaries may underestimate wide QRS complexes or truncate terminal S waves [M1].
