# Verification report (ecg_id 17165: CD over HYP)

Claims: 16 (pass 14, warn 0, fail 2); untagged clinical sentences: 0

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 2, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | status | claim | tags | check results |
|---|---|---|---|---|
| 1 | pass | The model predicted Conduction Disturbance (CD) with a calibrated probability of 0.98, compared to Hypertrophy (HYP) at 0.58 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | pass | Overall attribution evidence slightly favored CD over HYP, with a net ΔIG share of +0.045 [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | pass | Lead V6, ST segment pushed the model towards CD over HYP [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | pass | Lead V6, undelineated samples pushed the model towards CD over HYP [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | pass | Lead V4, ST segment pushed the model towards CD over HYP [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | pass | Lead I, QRS complex pushed the model towards HYP over CD [E4]. | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | pass | Lead V1, ST segment pushed the model towards HYP over CD [E5]. | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | pass | The measured QRS duration is 70 ms, which is normal [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | fail | Sokolow-Lyon voltage (0.36 mV) and Cornell voltage (0.57 mV) criteria for hypertrophy are not met [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **fail** (measured value does not show lvh_voltage)<br>attribution_crosscheck: **pass** |
| 10 | pass | All ST-segment measurements at J+60 ms remain within predefined normal thresholds across all leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | pass | T waves are inverted in lead III [M4], lead aVR [M5], and lead V1 [M8], and flat in lead aVF [M7]. | M4, M5, M8, M7 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | pass | Reference textbook passages outline general definitions for intraventricular conduction delays [T1], QRS and PR interval normal ranges [T2, T5], first-degree AV block [T3], and biventricular hypertrophy criteria [T4]. | T1, T2, T5, T3, T4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | pass | Retreived training records with similar attribution profiles were predominantly labeled as CD, frequently involving ST segments and undelineated samples [C1, C2, C3, C4, C5]. | C1, C2, C3, C4, C5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | pass | The contrast class HYP has a high calibrated probability of 0.58, indicating significant overlap in class assignments [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | pass | The net attribution evidence favoring CD over HYP is weak (+0.045 net share) [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 16 | fail | Measured features show a normal QRS duration and no hypertrophy voltage criteria [M1]; however, delineation rules note that wide QRS boundaries can sometimes be underestimated [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **fail** (measured value does not show qrs_prolonged)<br>attribution_crosscheck: **pass** |
