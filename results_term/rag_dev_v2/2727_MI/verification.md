# Verification report (ecg_id 2727: MI over HYP)

Claims: 17 (pass 16, warn 1, fail 0); untagged clinical sentences: 0

Failures per check: tag_completeness 0, tag_validity 0, semantic_consistency 0, attribution_crosscheck 0
Warnings per check: tag_completeness 0, tag_validity 0, semantic_consistency 1, attribution_crosscheck 0

| # | status | claim | tags | check results |
|---|---|---|---|---|
| 1 | pass | The model predicted Myocardial Infarction (MI) with a calibrated probability of 0.67, closely followed by Hypertrophy (HYP) at 0.64 [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 2 | pass | Early evaluation shows the total net attribution evidence is negative (-0.012), with only 2 cells supporting MI over HYP relative to a flat baseline [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 3 | pass | Lead III, QRS complex pushed the model towards MI over HYP [E1]. | E1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 4 | pass | Lead aVF, QRS complex pushed the model towards MI over HYP [E2]. | E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 5 | pass | Lead V5, QRS complex pushed the model towards HYP over MI [E3]. | E3 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 6 | pass | The total net attribution is negative (-0.012), indicating that relative to a flat baseline, overall attribution pushed the model towards HYP rather than MI [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 7 | pass | The QRS duration is normal at 90 ms [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 8 | pass | Neither Sokolow-Lyon voltage (3.31 mV) nor Cornell voltage (2.03 mV) criteria for hypertrophy are met [M1]. | M1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 9 | pass | ST-segment measurements in all leads are within normal thresholds, including lead V3 ST level at +0.19 mV against a threshold of 0.20 mV [M2-M13]. | M2, M3, M4, M5, M6, M7, M8, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 10 | pass | T waves are inverted in lead aVR [M5] and lead aVL [M6]. | M5, M6 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 11 | pass | T waves are flat in lead I [M2] and lead V1 [M8]. | M2, M8 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 12 | pass | T waves are upright in lead II [M3], lead III [M4], lead aVF [M7], lead V2 [M9], lead V3 [M10], lead V4 [M11], lead V5 [M12], and lead V6 [M13]. | M3, M4, M7, M9, M10, M11, M12, M13 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 13 | pass | Textbook references describe localization of coronary territories [T1], secondary ST-T changes in LBBB [T2], right ventricular infarction [T3], pathological Q wave definitions [T4], and the evolution of MI ST-T changes [T5]. | T1, T2, T3, T4, T5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 14 | pass | Similar training cases present historical comparisons where the model evaluated MI against HYP [C1, C2, C3, C4, C5]. | C1, C2, C3, C4, C5 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 15 | pass | The calibrated probability for MI (0.67) is only slightly above the contrast class HYP (0.64) [P1]. | P1 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
| 16 | warn | Attribution evidence for MI is weak, containing only two supporting cells with small positive shares [E0, E1, E2]. | E0, E1, E2 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **warn** (attribution claim without the explicit 'towards X over Y' contrast)<br>attribution_crosscheck: **pass** |
| 17 | pass | Because total net attribution is negative, relative to a flat baseline the overall signal pushed the model more towards HYP than MI [E0]. | E0 | tag_completeness: **pass**<br>tag_validity: **pass**<br>semantic_consistency: **pass**<br>attribution_crosscheck: **pass** |
