# Verification report (ecg_id 21837: NORM over MI)

Claims: 15 (pass 14, warn 1, fail 0); untagged clinical sentences: 0

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 1, attribution_crosscheck 0

| # | status | claim | tags | check results |
|---|---|---|---|---|
| 1 | pass | The model predicted Normal ECG (NORM) with a calibrated probability of 0.98, while the contrast class Myocardial Infarction (MI) had a probability of 0.00 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | pass | The net attribution evidence favored NORM over MI with a total net ΔIG share of +0.111 [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | pass | The lead aVR QRS complex pushed the model towards NORM over MI [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | pass | The lead II QRS complex, lead V6 QRS complex, lead aVR T wave, and lead aVF QRS complex also pushed the model towards NORM over MI [E2, E3, E4, E5]. | E2, E3, E4, E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | pass | Conversely, the lead V4 QRS complex pushed the model towards MI over NORM [E6]. | E6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | pass | The lead V3 QRS complex, lead V2 QRS complex, lead aVL QRS complex, and lead V1 QRS complex also pushed the model towards MI over NORM [E7, E8, E9, E10]. | E7, E8, E9, E10 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | pass | Record-level QRS duration was prolonged at 135 ms [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | pass | Neither Sokolow-Lyon nor Cornell voltage criteria for hypertrophy were met [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | pass | Measured ST elevation at J+60 ms was present in lead V1 (+0.11 mV) and lead V2 (+0.23 mV) [M8, M9]. | M8, M9 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | pass | ST segment levels at J+60 ms remained within normal thresholds in lead I, lead II, lead III, lead aVR, lead aVL, lead aVF, lead V3, lead V4, lead V5, and lead V6 [M2, M3, M4, M5, M6, M7, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | pass | T waves were inverted in lead aVR, flat in lead III, lead aVF, and lead V1, and upright in lead I, lead II, lead aVL, lead V2, lead V3, lead V4, lead V5, and lead V6 [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | pass | Retrieved textbook references review features of left bundle branch block, pathological Q waves, coronary territory mapping, and septal Q waves [T1, T2, T3, T4, T5]. | T1, T2, T3, T4, T5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | warn | Reference cases with similar attribution profiles were NORM training records correctly classified as NORM [C1, C2, C3, C4, C5]. | C1, C2, C3, C4, C5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **warn** (similarity to cited passages/cases is borderline (0.43))<br>attribution_crosscheck: **pass** |
| 14 | pass | The contrast class MI had a very low calibrated probability of 0.00, indicating that the model did not seriously consider MI as an active prediction [P1, E0]. | P1, E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | pass | Signal measurements note that at 100 Hz resolution, prolonged QRS boundaries may undergo underestimation or truncation of terminal S waves [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
