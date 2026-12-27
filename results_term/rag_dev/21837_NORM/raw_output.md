<!-- gemini gemini-3.6-flash (version 3.6-flash-07-2026), settings {"model": "gemini-3.6-flash", "model_version": "3.6-flash-07-2026", "temperature": 0.0, "max_output_tokens": 16384, "thinking_level": "medium", "seed": 0} -->

Summary
The model predicted Normal ECG (NORM) with a calibrated probability of 0.98, while the contrast class Myocardial Infarction (MI) had a probability of 0.00 [P1]. The net attribution evidence favored NORM over MI with a total net ΔIG share of +0.111 [E0].

Attribution evidence
The lead aVR QRS complex pushed the model towards NORM over MI [E1]. The lead II QRS complex, lead V6 QRS complex, lead aVR T wave, and lead aVF QRS complex also pushed the model towards NORM over MI [E2, E3, E4, E5]. Conversely, the lead V4 QRS complex pushed the model towards MI over NORM [E6]. The lead V3 QRS complex, lead V2 QRS complex, lead aVL QRS complex, and lead V1 QRS complex also pushed the model towards MI over NORM [E7, E8, E9, E10].

Measured findings
Record-level QRS duration was prolonged at 135 ms [M1]. Neither Sokolow-Lyon nor Cornell voltage criteria for hypertrophy were met [M1]. Measured ST elevation at J+60 ms was present in lead V1 (+0.11 mV) and lead V2 (+0.23 mV) [M8, M9]. ST segment levels at J+60 ms remained within normal thresholds in lead I, lead II, lead III, lead aVR, lead aVL, lead aVF, lead V3, lead V4, lead V5, and lead V6 [M2, M3, M4, M5, M6, M7, M10, M11, M12, M13]. T waves were inverted in lead aVR, flat in lead III, lead aVF, and lead V1, and upright in lead I, lead II, lead aVL, lead V2, lead V3, lead V4, lead V5, and lead V6 [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13].

Reference context
Retrieved textbook references review features of left bundle branch block, pathological Q waves, coronary territory mapping, and septal Q waves [T1, T2, T3, T4, T5]. Reference cases with similar attribution profiles were NORM training records correctly classified as NORM [C1, C2, C3, C4, C5].

Limitations and confidence
The contrast class MI had a very low calibrated probability of 0.00, indicating that the model did not seriously consider MI as an active prediction [P1, E0]. Signal measurements note that at 100 Hz resolution, prolonged QRS boundaries may undergo underestimation or truncation of terminal S waves [M1].
