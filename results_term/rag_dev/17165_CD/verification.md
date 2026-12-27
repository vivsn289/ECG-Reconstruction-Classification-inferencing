# Verification report (ecg_id 17165: CD over HYP)

Claims: 16 (pass 16, warn 0, fail 0); untagged clinical sentences: 0

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0

| # | status | claim | tags | check results |
|---|---|---|---|---|
| 1 | pass | The model predicted Conduction Disturbance (CD) with a calibrated probability of 0.98 over the contrast class Hypertrophy (HYP) at 0.58 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | pass | The overall net attribution evidence pushing the model towards CD over HYP was weak, with a net ΔIG share of +0.045 [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | pass | Lead V6, ST segment pushed the model towards CD over HYP [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | pass | Lead V6, undelineated samples pushed the model towards CD over HYP [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | pass | Lead V4, ST segment pushed the model towards CD over HYP [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | pass | Lead I, QRS complex pushed the model towards HYP over CD [E4]. | E4 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | pass | Lead V1, ST segment pushed the model towards HYP over CD [E5]. | E5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | pass | Record-level QRS duration was 70 ms, which is within the normal range [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | pass | Neither Sokolow-Lyon nor Cornell voltage criteria for hypertrophy were met [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | pass | ST-segment levels were within normal thresholds in all leads [M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | pass | T waves were inverted in lead III [M4], lead aVR [M5], and lead V1 [M8]; flat in lead aVF [M7]; and upright in lead I [M2], lead II [M3], lead aVL [M6], lead V2 [M9], lead V3 [M10], lead V4 [M11], lead V5 [M12], and lead V6 [M13]. | M4, M5, M8, M7, M2, M3, M6, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | pass | Textbook reference material describes nonspecific intraventricular conduction delay as QRS widening beyond 110 ms [T1] and normal QRS duration as under 120 ms [T2]. | T1, T2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | pass | In retrieved training record 45, which carried true labels for both CD and HYP, the model similarly predicted CD over HYP [C1]. | C1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | pass | The attribution evidence favoring CD over HYP is weak, consisting of only three supporting cells and a low total net ΔIG share of +0.045 [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | pass | The contrast class HYP maintains a high calibrated probability of 0.58, indicating substantial competing model output for hypertrophy [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 16 | pass | Although CD is predicted with a probability of 0.98 [P1], the measured QRS duration is normal at 70 ms [M1]. | P1, M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
