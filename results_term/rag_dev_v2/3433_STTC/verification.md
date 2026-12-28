# Verification report (ecg_id 3433: STTC over CD)

Claims: 18 (pass 16, warn 0, fail 2); untagged clinical sentences: 0

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 1, attribution_crosscheck 1
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | status | claim | tags | check results |
|---|---|---|---|---|
| 1 | pass | The model predicted ST/T Change (STTC) with a calibrated probability of 0.96, while the contrast class Conduction Disturbance (CD) had a low calibrated probability of 0.14 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | pass | Relative to a flat baseline, the total net ΔIG share is -0.031, with only 3 cells supporting STTC; most attributed regions pushed the model towards CD rather than STTC [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | pass | The QRS complex in Lead V2 pushed the model towards STTC over CD [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | fail | The QRS complex in Lead I pushed the model towards STTC over CD [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **fail** (QRS (all leads): signed share -0.023 has the wrong sign for this direction) |
| 5 | pass | The QRS complex in Lead aVL pushed the model towards STTC over CD [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | pass | The QRS complex in Lead aVR pushed the model towards CD over STTC [E4]. | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | pass | The QRS complex in Lead V1 pushed the model towards CD over STTC [E5]. | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | pass | The QRS complex in Lead V4 pushed the model towards CD over STTC [E6]. | E6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | pass | The QRS complex in Lead V3 pushed the model towards CD over STTC [E7]. | E7 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | pass | The QRS complex in Lead V5 pushed the model towards CD over STTC [E8]. | E8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | pass | The record-level QRS duration was measured at 95 ms, which is within the normal range [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | pass | Voltage criteria for hypertrophy were not met, with Sokolow-Lyon at 2.28 mV and Cornell at 1.37 mV [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | pass | ST-segment levels at J+60 ms were within normal thresholds in all leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | pass | T waves were measured as flat in Lead I [M2], Lead II [M3], Lead III [M4], Lead aVR [M5], Lead aVL [M6], Lead aVF [M7], Lead V1 [M8], Lead V2 [M9], Lead V3 [M10], Lead V4 [M11], Lead V5 [M12], and Lead V6 [M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | pass | Retrieved textbook passages describe general definitions for normal QRS duration [T2] and conduction disturbances including LBBB [T1], IVCD [T3], first-degree AV block [T4], and RBBB [T5]. | T2, T1, T3, T4, T5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 16 | pass | Similar training cases showed matching attribution patterns with negative net evidence in records where STTC was predicted over CD [C1, C2, C3, C4, C5]. | C1, C2, C3, C4, C5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 17 | fail | The model's attribution evidence towards STTC over CD is weak and mixed, given that the net ΔIG is negative (-0.031) and supported by only 3 cells [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **fail** (claim says the net evidence pushed towards STTC, but the total net share is -0.031)<br>attribution_crosscheck: **pass** |
| 18 | pass | The contrast class CD has a low calibrated probability of 0.14, well below its decision threshold of 0.44 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
