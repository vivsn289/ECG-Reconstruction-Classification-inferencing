# Verification report (ecg_id 21837: NORM over MI)

Claims: 20 (pass 17, warn 1, fail 2); untagged clinical sentences: 0

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 2, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 1, attribution_crosscheck 0

| # | status | claim | tags | check results |
|---|---|---|---|---|
| 1 | pass | The model predicted Normal ECG (NORM) with a calibrated probability of 0.98, while Myocardial Infarction (MI) received a probability of 0.00 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | pass | The QRS complex in Lead aVR pushed the model towards NORM over MI [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | pass | The QRS complex in Lead II pushed the model towards NORM over MI [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | pass | The QRS complex in Lead V6 pushed the model towards NORM over MI [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | pass | The T wave in Lead aVR pushed the model towards NORM over MI [E4]. | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | pass | The QRS complex in Lead aVF pushed the model towards NORM over MI [E5]. | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | pass | The QRS complex in Lead V4 pushed the model towards MI over NORM [E6]. | E6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | pass | The QRS complex in Lead V3 pushed the model towards MI over NORM [E7]. | E7 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | pass | The QRS complex in Lead V2 pushed the model towards MI over NORM [E8]. | E8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | pass | The QRS complex in Lead aVL pushed the model towards MI over NORM [E9]. | E9 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | pass | The QRS complex in Lead V1 pushed the model towards MI over NORM [E10]. | E10 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | pass | Record measurements show a prolonged QRS duration of 135 ms [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | fail | Sokolow-Lyon and Cornell voltage criteria for hypertrophy were not met [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **fail** (measured value does not show lvh_voltage)<br>attribution_crosscheck: **pass** |
| 14 | pass | ST elevation is present in Lead V1 (+0.11 mV) [M8] and Lead V2 (+0.23 mV) [M9]. | M8, M9 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | pass | ST levels are within normal thresholds in Lead I [M2], Lead II [M3], Lead III [M4], Lead aVR [M5], Lead aVL [M6], Lead aVF [M7], Lead V3 [M10], Lead V4 [M11], Lead V5 [M12], and Lead V6 [M13]. | M2, M3, M4, M5, M6, M7, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 16 | pass | T waves are upright in Lead I [M2], Lead II [M3], Lead aVL [M6], Lead V2 [M9], Lead V3 [M10], Lead V4 [M11], Lead V5 [M12], and Lead V6 [M13]; flat in Lead III [M4], Lead aVF [M7], and Lead V1 [M8]; and inverted in Lead aVR [M5]. | M2, M3, M6, M9, M10, M11, M12, M13, M4, M7, M8, M5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 17 | pass | Retrieved textbook references outline general electrocardiographic concepts regarding conduction disturbances [T1], Q wave criteria [T2, T5], coronary territory mapping [T3], and MI evolution [T4]. | T1, T2, T5, T3, T4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 18 | warn | Similar training cases displaying this attribution pattern were verified NORM cases in the reference dataset [C1, C2, C3, C4, C5]. | C1, C2, C3, C4, C5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **warn** (similarity to cited passages/cases is borderline (0.32))<br>attribution_crosscheck: **pass** |
| 19 | pass | The contrast class probability for MI is 0.00, indicating the model did not seriously consider MI [P1, E0]. | P1, E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 20 | fail | Lead II delineation boundaries may underestimate wide QRS complexes or truncate terminal S waves [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **fail** (leads ['II'] are not in any cited item)<br>attribution_crosscheck: **pass** |
